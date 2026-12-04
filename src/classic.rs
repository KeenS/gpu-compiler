#![allow(dead_code)]

//! Sparse baseline for the bulk-synchronous optimizer.
//!
//! The production passes sweep a dense lattice or a bitset every round.
//! These are the textbook solvers for the same fixpoint: a Wegman–Zadeck
//! worklist, Cooper–Harvey–Kennedy immediate dominators, hash value
//! numbering, a liveness worklist, and a linear pack. `live_rounds` counts
//! worklist steps.

use std::collections::{HashMap, VecDeque};

use super::{
    Cell, CfgGpu, F_CSE, F_PURE, NO_BLOCK, NO_TEMP, OP_BRANCH, OP_COPY, OP_NOP, OP_PHI, OP_SWITCH,
    add_uses, apply_sccp, aux_len, aux_start, cell_at, clear_bit, compress, congruent, dce_block,
    dominates, edge_count, edge_index, edge_stride, eval_inst, hoist, peephole_at, root_of,
    set_bit, succ_of, test_bit, use_counts, word, write_cell,
};

pub(super) fn optimize_cfg_classic(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    blocks: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_blocks: u32,
    exit_block: u32,
    result_temp: u32,
    true_id: u32,
    false_id: u32,
) -> std::result::Result<CfgGpu, String> {
    let n_inst = (insts.len() / 8) as u32;
    if n_inst == 0 || n_blocks == 0 || n_temps == 0 {
        return Ok(CfgGpu {
            insts: insts.to_vec(),
            aux: aux.to_vec(),
            roots: (0..n_temps).collect(),
            folded: 0,
            cse: 0,
            dce: 0,
            live_rounds: 0,
            packed: Vec::new(),
        });
    }
    if n_temps > 1024 {
        return Err("a function has more than 1024 temporaries".into());
    }
    if n_blocks > 1024 {
        return Err("a function has more than 1024 blocks".into());
    }
    let mut blocks = blocks.to_vec();
    let mut folded = 0u32;
    let mut buf_a = insts.to_vec();
    let mut buf_b = vec![0u32; insts.len()];
    sccp_worklist(
        &mut buf_a,
        &mut blocks,
        aux,
        defs,
        block_of,
        n_temps,
        n_inst,
        n_blocks,
        true_id,
        false_id,
    )?;
    for _ in 0..n_inst.max(1) {
        let mut dirty = 0u32;
        for inst in 0..n_inst {
            let (words, did) = peephole_at(&buf_a, defs, n_temps, n_inst, inst);
            let base = inst as usize * 8;
            buf_b[base..base + 8].copy_from_slice(&words);
            if did {
                folded = folded.wrapping_add(1);
                dirty = dirty.wrapping_add(1);
            }
        }
        std::mem::swap(&mut buf_a, &mut buf_b);
        if dirty == 0 {
            break;
        }
    }

    let mut roots_a: Vec<u32> = (0..n_temps).collect();
    let mut roots_b = roots_a.clone();
    for inst in 0..n_inst {
        let dst = word(&buf_a, inst, 1);
        if dst == NO_TEMP || dst >= n_temps {
            continue;
        }
        let op = word(&buf_a, inst, 0);
        if op == OP_COPY {
            let src = word(&buf_a, inst, 2);
            roots_b[dst as usize] = if src != NO_TEMP && src < n_temps {
                src
            } else {
                dst
            };
        } else {
            roots_b[dst as usize] = dst;
        }
    }
    std::mem::swap(&mut roots_a, &mut roots_b);
    for _ in 0..12 {
        compress(&roots_a, &mut roots_b, n_temps);
        std::mem::swap(&mut roots_a, &mut roots_b);
    }
    let dom = dominators_classic(&blocks, n_blocks)?;
    let uses = use_counts(&buf_a, aux, n_inst, n_temps);
    let mut cse = 0u32;
    hoist(
        &mut buf_a, aux, defs, &roots_a, &dom, &uses, block_of, n_temps, n_inst, n_blocks, &mut cse,
    );
    link_hash(
        &buf_a,
        aux,
        block_of,
        &dom,
        &mut roots_a,
        &mut roots_b,
        n_temps,
        n_inst,
        n_blocks,
        &mut cse,
    );
    let roots = roots_a;
    let aux_out: Vec<u32> = aux
        .iter()
        .copied()
        .map(|temp| root_of(&roots, temp, n_temps))
        .collect();
    for inst in 0..n_inst {
        let base = inst as usize * 8;
        buf_b[base..base + 8].copy_from_slice(&buf_a[base..base + 8]);
        let op = buf_a[base];
        let dst = buf_a[base + 1];
        if op == OP_NOP {
            continue;
        }
        buf_b[base + 2] = root_of(&roots, buf_a[base + 2], n_temps);
        buf_b[base + 3] = root_of(&roots, buf_a[base + 3], n_temps);
        let flags = buf_a[base + 6];
        let drop_copy = op == OP_COPY;
        let drop_dup =
            flags & F_CSE != 0 && dst != NO_TEMP && dst < n_temps && roots[dst as usize] != dst;
        if drop_copy || drop_dup {
            buf_b[base] = OP_NOP;
            buf_b[base + 2] = NO_TEMP;
            buf_b[base + 3] = NO_TEMP;
            buf_b[base + 7] = 0;
        }
    }
    std::mem::swap(&mut buf_a, &mut buf_b);

    let words = n_temps.div_ceil(32).max(1) as usize;
    let stride = words * 2;
    let mut live = vec![0u32; n_blocks as usize * stride];
    let preds = predecessors(&blocks, n_blocks);
    let live_rounds = live_worklist(
        &buf_a,
        &blocks,
        &aux_out,
        &roots,
        &mut live,
        &preds,
        n_temps,
        n_blocks,
        words,
        exit_block,
        result_temp,
    )?;
    let mut dce = 0u32;
    buf_b.copy_from_slice(&buf_a);
    for block in 0..n_blocks {
        dce = dce.wrapping_add(dce_block(
            &buf_a, &mut buf_b, &blocks, &aux_out, &live, n_temps, words, block,
        ));
    }
    let final_insts = buf_b;
    let packed = linear_pack(&final_insts, n_inst);
    Ok(CfgGpu {
        insts: final_insts,
        aux: aux_out,
        roots,
        folded,
        cse,
        dce,
        live_rounds,
        packed,
    })
}

pub(super) fn dominators_classic(
    blocks: &[u32],
    n_blocks: u32,
) -> std::result::Result<Vec<u32>, String> {
    if n_blocks == 0 {
        return Ok(Vec::new());
    }
    let preds = predecessors(blocks, n_blocks);
    let (rpo, rpo_of) = reverse_postorder(blocks, n_blocks);
    let mut idom = vec![NO_BLOCK; n_blocks as usize];
    idom[0] = 0;
    let cap = n_blocks.saturating_add(2);
    let mut settled = false;
    for _ in 0..cap {
        let mut changed = false;
        for &block in rpo.iter().skip(1) {
            let mut new_idom = NO_BLOCK;
            for &pred in &preds[block as usize] {
                if idom[pred as usize] == NO_BLOCK {
                    continue;
                }
                if new_idom == NO_BLOCK {
                    new_idom = pred;
                } else {
                    new_idom = intersect(&idom, &rpo_of, new_idom, pred);
                }
            }
            if new_idom == NO_BLOCK {
                continue;
            }
            if idom[block as usize] != new_idom {
                idom[block as usize] = new_idom;
                changed = true;
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err("dominators did not converge".into());
    }
    Ok(materialize(&idom, &rpo_of, n_blocks))
}

fn sccp_worklist(
    insts: &mut [u32],
    blocks: &mut [u32],
    aux: &[u32],
    defs: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    true_id: u32,
    false_id: u32,
) -> std::result::Result<(), String> {
    let mut lat = vec![0u32; n_temps as usize * 4];
    for temp in 0..n_temps {
        let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
        let cell = if def == NO_TEMP || def >= n_inst {
            super::top()
        } else {
            super::bot()
        };
        write_cell(&mut lat, temp, cell);
    }
    let stride = edge_stride(blocks, n_blocks);
    let mut edges = vec![0u32; n_blocks as usize * stride as usize];
    let mut reach = vec![0u32; n_blocks as usize];
    reach[0] = 1;
    let users = use_lists(insts, aux, n_inst, n_temps);
    let mut ssa = VecDeque::new();
    let mut cfg = VecDeque::new();
    let mut in_ssa = vec![false; n_temps as usize];
    let mut in_cfg = vec![false; n_blocks as usize];
    enqueue_defs(insts, blocks, &mut ssa, &mut in_ssa, n_temps, 0);
    enqueue_cfg(&mut cfg, &mut in_cfg, 0);

    let cap = (n_temps as u64)
        .saturating_mul(8)
        .saturating_add((n_blocks as u64).saturating_mul(8))
        .saturating_add(32);
    let mut steps = 0u64;
    while !ssa.is_empty() || !cfg.is_empty() {
        if steps >= cap {
            return Err("constant propagation did not converge".into());
        }
        steps += 1;
        if let Some(temp) = ssa.pop_front() {
            in_ssa[temp as usize] = false;
            if !lattice_changed(
                insts, aux, blocks, defs, block_of, &lat, &edges, n_temps, n_inst, n_blocks,
                true_id, false_id, &reach, temp, stride,
            ) {
                continue;
            }
            let cell = eval_defined(
                insts, aux, blocks, defs, block_of, &lat, &edges, n_temps, n_inst, n_blocks,
                true_id, false_id, &reach, temp, stride,
            );
            write_cell(&mut lat, temp, cell);
            for &user in &users[temp as usize] {
                let op = word(insts, user, 0);
                if op == OP_BRANCH || op == OP_SWITCH {
                    let block = block_of.get(user as usize).copied().unwrap_or(0);
                    enqueue_cfg(&mut cfg, &mut in_cfg, block);
                    continue;
                }
                let dst = word(insts, user, 1);
                if dst == NO_TEMP || dst >= n_temps {
                    continue;
                }
                let home = block_of.get(user as usize).copied().unwrap_or(0);
                if reach.get(home as usize).copied().unwrap_or(0) == 1 {
                    enqueue_ssa(&mut ssa, &mut in_ssa, dst);
                }
            }
        } else if let Some(block) = cfg.pop_front() {
            in_cfg[block as usize] = false;
            if reach.get(block as usize).copied().unwrap_or(0) == 0 {
                continue;
            }
            let bits = if reach.get(block as usize).copied().unwrap_or(0) == 1 {
                super::edge_bits(insts, blocks, &lat, n_temps, block, stride)
            } else {
                vec![0u32; stride as usize]
            };
            for lane in 0..stride {
                let slot = edge_index(block, lane, stride);
                let old = edges.get(slot).copied().unwrap_or(0);
                let new = bits.get(lane as usize).copied().unwrap_or(0);
                if slot < edges.len() {
                    edges[slot] = new;
                }
                flow_edge(
                    insts,
                    blocks,
                    &mut reach,
                    &mut ssa,
                    &mut cfg,
                    &mut in_ssa,
                    &mut in_cfg,
                    n_temps,
                    succ_of(blocks, block, lane),
                    old,
                    new,
                );
            }
        }
    }
    apply_sccp(
        insts, aux, blocks, block_of, &lat, &edges, &reach, n_temps, n_inst, n_blocks, stride,
    );
    Ok(())
}

fn lattice_changed(
    insts: &[u32],
    aux: &[u32],
    blocks: &[u32],
    defs: &[u32],
    block_of: &[u32],
    lat: &[u32],
    edges: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    true_id: u32,
    false_id: u32,
    reach: &[u32],
    temp: u32,
    stride: u32,
) -> bool {
    let next = eval_defined(
        insts, aux, blocks, defs, block_of, lat, edges, n_temps, n_inst, n_blocks, true_id,
        false_id, reach, temp, stride,
    );
    cell_at(lat, temp, n_temps) != next
}

fn eval_defined(
    insts: &[u32],
    aux: &[u32],
    blocks: &[u32],
    defs: &[u32],
    block_of: &[u32],
    lat: &[u32],
    edges: &[u32],
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    true_id: u32,
    false_id: u32,
    reach: &[u32],
    temp: u32,
    stride: u32,
) -> Cell {
    let def = defs.get(temp as usize).copied().unwrap_or(NO_TEMP);
    if def == NO_TEMP || def >= n_inst {
        return super::top();
    }
    let block = block_of.get(def as usize).copied().unwrap_or(0);
    if reach.get(block as usize).copied().unwrap_or(0) == 0 {
        return super::bot();
    }
    eval_inst(
        insts, aux, blocks, lat, edges, block_of, n_blocks, n_temps, def, true_id, false_id, stride,
    )
}

fn flow_edge(
    insts: &[u32],
    blocks: &[u32],
    reach: &mut [u32],
    ssa: &mut VecDeque<u32>,
    cfg: &mut VecDeque<u32>,
    in_ssa: &mut [bool],
    in_cfg: &mut [bool],
    n_temps: u32,
    succ: u32,
    old: u32,
    new: u32,
) {
    if succ == NO_BLOCK || succ as usize >= reach.len() {
        return;
    }
    if new == 1 && old == 0 {
        let first = reach[succ as usize] == 0;
        reach[succ as usize] = 1;
        if first {
            enqueue_defs(insts, blocks, ssa, in_ssa, n_temps, succ);
            enqueue_cfg(cfg, in_cfg, succ);
        } else {
            enqueue_phis(insts, blocks, ssa, in_ssa, n_temps, succ);
        }
    } else if new == 0 && old == 1 {
        enqueue_phis(insts, blocks, ssa, in_ssa, n_temps, succ);
    }
}

fn enqueue_defs(
    insts: &[u32],
    blocks: &[u32],
    ssa: &mut VecDeque<u32>,
    in_ssa: &mut [bool],
    n_temps: u32,
    block: u32,
) {
    let start = blocks[block as usize * 4];
    let count = blocks[block as usize * 4 + 1];
    for k in 0..count {
        let dst = word(insts, start + k, 1);
        if dst != NO_TEMP && dst < n_temps {
            enqueue_ssa(ssa, in_ssa, dst);
        }
    }
}

fn enqueue_phis(
    insts: &[u32],
    blocks: &[u32],
    ssa: &mut VecDeque<u32>,
    in_ssa: &mut [bool],
    n_temps: u32,
    block: u32,
) {
    let start = blocks[block as usize * 4];
    let count = blocks[block as usize * 4 + 1];
    for k in 0..count {
        let inst = start + k;
        if word(insts, inst, 0) != OP_PHI {
            continue;
        }
        let dst = word(insts, inst, 1);
        if dst != NO_TEMP && dst < n_temps {
            enqueue_ssa(ssa, in_ssa, dst);
        }
    }
}

fn enqueue_ssa(ssa: &mut VecDeque<u32>, in_ssa: &mut [bool], temp: u32) {
    if in_ssa[temp as usize] {
        return;
    }
    in_ssa[temp as usize] = true;
    ssa.push_back(temp);
}

fn enqueue_cfg(cfg: &mut VecDeque<u32>, in_cfg: &mut [bool], block: u32) {
    if block as usize >= in_cfg.len() || in_cfg[block as usize] {
        return;
    }
    in_cfg[block as usize] = true;
    cfg.push_back(block);
}

fn use_lists(insts: &[u32], aux: &[u32], n_inst: u32, n_temps: u32) -> Vec<Vec<u32>> {
    let mut users = vec![Vec::new(); n_temps as usize];
    for inst in 0..n_inst {
        let mut note = |temp: u32| {
            if temp != NO_TEMP && temp < n_temps {
                users[temp as usize].push(inst);
            }
        };
        note(word(insts, inst, 2));
        note(word(insts, inst, 3));
        let packed = word(insts, inst, 7);
        let start = aux_start(packed) as usize;
        let n = aux_len(packed) as usize;
        for k in 0..n {
            note(aux.get(start + k).copied().unwrap_or(NO_TEMP));
        }
    }
    users
}

fn link_hash(
    insts: &[u32],
    aux: &[u32],
    block_of: &[u32],
    dom: &[u32],
    roots_a: &mut Vec<u32>,
    roots_b: &mut Vec<u32>,
    n_temps: u32,
    n_inst: u32,
    n_blocks: u32,
    cse: &mut u32,
) {
    let dom_words = n_blocks.div_ceil(32).max(1);
    for _ in 0..n_inst.max(1) {
        roots_b.copy_from_slice(roots_a);
        let mut added = 0u32;
        let mut table: HashMap<u64, Vec<u32>> = HashMap::new();
        for inst in 0..n_inst {
            let dst = word(insts, inst, 1);
            let op = word(insts, inst, 0);
            let flags = word(insts, inst, 6);
            let numbered = dst != NO_TEMP
                && dst < n_temps
                && op != OP_NOP
                && op != OP_COPY
                && flags & F_CSE != 0;
            if dst != NO_TEMP && dst < n_temps && !numbered {
                roots_b[dst as usize] = root_of(roots_a, dst, n_temps);
            } else if numbered
                && !phi_identity(insts, aux, roots_a, roots_b, n_temps, inst, &mut added)
            {
                let block = block_of.get(inst as usize).copied().unwrap_or(0);
                let mut chosen = root_of(roots_a, dst, n_temps);
                let key = vn_hash(insts, aux, roots_a, n_temps, inst);
                if let Some(bucket) = table.get(&key) {
                    for &earlier in bucket {
                        if !congruent(insts, aux, roots_a, n_temps, earlier, inst) {
                            continue;
                        }
                        let earlier_block = block_of.get(earlier as usize).copied().unwrap_or(0);
                        if !dominates(dom, dom_words, earlier_block, block, n_blocks) {
                            continue;
                        }
                        let cand = root_of(roots_a, word(insts, earlier, 1), n_temps);
                        if cand != chosen {
                            added = added.wrapping_add(1);
                        }
                        chosen = cand;
                        break;
                    }
                }
                roots_b[dst as usize] = chosen;
            }
            if op != OP_NOP && op != OP_COPY {
                let key = vn_hash(insts, aux, roots_a, n_temps, inst);
                table.entry(key).or_default().push(inst);
            }
        }
        std::mem::swap(roots_a, roots_b);
        for _ in 0..12 {
            compress(roots_a, roots_b, n_temps);
            std::mem::swap(roots_a, roots_b);
        }
        *cse = cse.wrapping_add(added);
        if added == 0 {
            break;
        }
    }
}

fn phi_identity(
    insts: &[u32],
    aux: &[u32],
    roots_a: &[u32],
    roots_b: &mut [u32],
    n_temps: u32,
    inst: u32,
    added: &mut u32,
) -> bool {
    if word(insts, inst, 0) != OP_PHI {
        return false;
    }
    let dst = word(insts, inst, 1);
    let packed = word(insts, inst, 7);
    let n = aux_len(packed);
    let start = aux_start(packed);
    if n == 0 {
        return false;
    }
    let first = root_of(
        roots_a,
        aux.get(start as usize).copied().unwrap_or(NO_TEMP),
        n_temps,
    );
    let mut same = true;
    for k in 1..n {
        let temp = aux.get((start + k) as usize).copied().unwrap_or(NO_TEMP);
        if root_of(roots_a, temp, n_temps) != first {
            same = false;
        }
    }
    if same && first != dst && first != NO_TEMP {
        roots_b[dst as usize] = first;
        if first != root_of(roots_a, dst, n_temps) {
            *added = added.wrapping_add(1);
        }
        return true;
    }
    false
}

fn vn_hash(insts: &[u32], aux: &[u32], roots: &[u32], n_temps: u32, inst: u32) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    hash = mix(hash, word(insts, inst, 0));
    hash = mix(hash, root_of(roots, word(insts, inst, 2), n_temps));
    hash = mix(hash, root_of(roots, word(insts, inst, 3), n_temps));
    hash = mix(hash, word(insts, inst, 4));
    hash = mix(hash, word(insts, inst, 5));
    let packed = word(insts, inst, 7);
    let n = aux_len(packed);
    let start = aux_start(packed);
    hash = mix(hash, n);
    for k in 0..n {
        let temp = aux.get((start + k) as usize).copied().unwrap_or(NO_TEMP);
        hash = mix(hash, root_of(roots, temp, n_temps));
    }
    hash
}

fn mix(hash: u64, value: u32) -> u64 {
    let mut x = hash ^ (value as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 27)
}

fn live_worklist(
    insts: &[u32],
    blocks: &[u32],
    aux: &[u32],
    roots: &[u32],
    live: &mut [u32],
    preds: &[Vec<u32>],
    n_temps: u32,
    n_blocks: u32,
    words: usize,
    exit_block: u32,
    result_temp: u32,
) -> std::result::Result<u32, String> {
    let mut queue = VecDeque::new();
    let mut queued = vec![false; n_blocks as usize];
    for block in 0..n_blocks {
        enqueue_cfg(&mut queue, &mut queued, block);
    }
    let cap = (n_blocks as u64)
        .saturating_mul((n_temps as u64).saturating_add(2))
        .saturating_add(1);
    let mut steps = 0u64;
    let mut pops = 0u32;
    while let Some(block) = queue.pop_front() {
        queued[block as usize] = false;
        if steps >= cap {
            return Err("liveness did not converge".into());
        }
        steps += 1;
        pops = pops.wrapping_add(1);
        if !recompute_live(
            insts,
            blocks,
            aux,
            roots,
            live,
            n_temps,
            words,
            exit_block,
            result_temp,
            block,
        ) {
            continue;
        }
        for &pred in &preds[block as usize] {
            enqueue_cfg(&mut queue, &mut queued, pred);
        }
    }
    Ok(pops)
}

fn recompute_live(
    insts: &[u32],
    blocks: &[u32],
    aux: &[u32],
    roots: &[u32],
    live: &mut [u32],
    n_temps: u32,
    words: usize,
    exit_block: u32,
    result_temp: u32,
    block: u32,
) -> bool {
    let mut cur = [0u32; 32];
    let stride = words * 2;
    let mut real = false;
    let slots = edge_count(blocks, block);
    for lane in 0..slots {
        let succ = succ_of(blocks, block, lane);
        if succ == NO_BLOCK {
            continue;
        }
        let base = succ as usize * stride;
        if base + words > live.len() {
            continue;
        }
        real = true;
        for word in 0..words {
            cur[word] |= live[base + word];
        }
    }
    if !real && block == exit_block {
        cur = [0u32; 32];
        let mut seeded = result_temp;
        if seeded != NO_TEMP && seeded < n_temps {
            seeded = roots[seeded as usize];
        }
        set_bit(&mut cur, seeded, n_temps);
    }
    let out_base = block as usize * stride + words;
    for word in 0..words {
        live[out_base + word] = cur[word];
    }
    let start = blocks[block as usize * 4];
    let count = blocks[block as usize * 4 + 1];
    if count > 0 {
        let mut k = count;
        while k > 0 {
            k -= 1;
            let inst = start + k;
            let op = word(insts, inst, 0);
            if op == OP_NOP {
                continue;
            }
            let dst = word(insts, inst, 1);
            let pure = word(insts, inst, 6) & F_PURE != 0;
            if pure && !test_bit(&cur, dst, n_temps) {
                continue;
            }
            clear_bit(&mut cur, dst, n_temps);
            add_uses(&mut cur, insts, aux, inst, n_temps);
        }
    }
    let in_base = block as usize * stride;
    let mut changed = false;
    for word in 0..words {
        if live[in_base + word] != cur[word] {
            changed = true;
        }
        live[in_base + word] = cur[word];
    }
    changed
}

fn linear_pack(insts: &[u32], n_inst: u32) -> Vec<u32> {
    let mut count = 0u32;
    let mut pos = vec![0u32; n_inst as usize];
    for inst in 0..n_inst as usize {
        if insts[inst * 8] != 0 {
            count += 1;
            pos[inst] = count;
        }
    }
    if count == 0 {
        return Vec::new();
    }
    let mut packed = vec![0u32; count as usize * 8];
    for inst in 0..n_inst as usize {
        if pos[inst] == 0 {
            continue;
        }
        let to = (pos[inst] - 1) as usize * 8;
        let from = inst * 8;
        packed[to..to + 8].copy_from_slice(&insts[from..from + 8]);
    }
    packed
}

fn predecessors(blocks: &[u32], n_blocks: u32) -> Vec<Vec<u32>> {
    let mut preds = vec![Vec::new(); n_blocks as usize];
    for pred in 0..n_blocks {
        let slots = edge_count(blocks, pred);
        for lane in 0..slots {
            let succ = succ_of(blocks, pred, lane);
            if succ >= n_blocks {
                continue;
            }
            let row = &mut preds[succ as usize];
            if !row.contains(&pred) {
                row.push(pred);
            }
        }
    }
    preds
}

fn reverse_postorder(blocks: &[u32], n_blocks: u32) -> (Vec<u32>, Vec<u32>) {
    let mut seen = vec![false; n_blocks as usize];
    let mut post = Vec::with_capacity(n_blocks as usize);
    let mut stack = vec![(0u32, false)];
    seen[0] = true;
    while let Some((block, ready)) = stack.pop() {
        if ready {
            post.push(block);
            continue;
        }
        stack.push((block, true));
        let slots = edge_count(blocks, block);
        for lane in (0..slots).rev() {
            let succ = succ_of(blocks, block, lane);
            if succ < n_blocks && !seen[succ as usize] {
                seen[succ as usize] = true;
                stack.push((succ, false));
            }
        }
    }
    post.reverse();
    let mut rpo_of = vec![u32::MAX; n_blocks as usize];
    for (index, &block) in post.iter().enumerate() {
        rpo_of[block as usize] = index as u32;
    }
    (post, rpo_of)
}

fn intersect(idom: &[u32], rpo_of: &[u32], mut left: u32, mut right: u32) -> u32 {
    let mut guard = 0u32;
    while left != right {
        if guard > idom.len() as u32 {
            break;
        }
        guard += 1;
        while rpo_of[left as usize] > rpo_of[right as usize] {
            let next = idom[left as usize];
            if next == NO_BLOCK || next == left {
                break;
            }
            left = next;
        }
        while rpo_of[right as usize] > rpo_of[left as usize] {
            let next = idom[right as usize];
            if next == NO_BLOCK || next == right {
                break;
            }
            right = next;
        }
    }
    left
}

fn materialize(idom: &[u32], rpo_of: &[u32], n_blocks: u32) -> Vec<u32> {
    let words = n_blocks.div_ceil(32).max(1) as usize;
    let mut dom = vec![0u32; n_blocks as usize * words];
    for block in 0..n_blocks {
        let base = block as usize * words;
        if rpo_of[block as usize] == u32::MAX {
            let bit = block & 31;
            let word = (block >> 5) as usize;
            dom[base + word] |= 1u32 << bit;
            continue;
        }
        let mut cursor = block;
        for _ in 0..n_blocks {
            let bit = cursor & 31;
            let word = (cursor >> 5) as usize;
            dom[base + word] |= 1u32 << bit;
            if cursor == 0 || idom[cursor as usize] == cursor {
                break;
            }
            let next = idom[cursor as usize];
            if next == NO_BLOCK {
                break;
            }
            cursor = next;
        }
    }
    dom
}

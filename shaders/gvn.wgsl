// Value numbering, fused into two workgroup dispatches.
// `prepare_main` writes the first parents and compresses them twelve times.
// The result stays in roots_b. `link_fused` repeats copy, link, and twelve
// compresses until a round links nothing, then copies once more if the
// fixpoint is not already in roots_b. Both root buffers stay bound so a
// round can flip without a new dispatch.

const OP_NOP: u32 = 0u;
const OP_COPY: u32 = 2u;
const NO_TEMP: u32 = 0xffffffffu;
const F_CSE: u32 = 2u;

struct Params {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    n_aux: u32,
    dom_words: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> insts: array<u32>;
@group(0) @binding(2) var<storage, read_write> roots_a: array<u32>;
@group(0) @binding(3) var<storage, read_write> roots_b: array<u32>;
@group(0) @binding(4) var<storage, read> blocks: array<u32>;
@group(0) @binding(5) var<storage, read> block_of: array<u32>;
@group(0) @binding(6) var<storage, read> aux: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> dom: array<u32>;
var<workgroup> link_quiet: u32;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_temps == 0xffffffffu) {
        let mix = insts[0] + roots_a[0] + blocks[0] + block_of[0] + aux[0] + dom[0];
        roots_b[0] = mix;
        atomicStore(&counters[0], mix);
    }
}

fn sync() {
    storageBarrier();
    workgroupBarrier();
}

fn iword(inst: u32, lane: u32) -> u32 {
    return insts[inst * 8u + lane];
}

fn aux_start(packed: u32) -> u32 {
    return packed & 0x000fffffu;
}

fn aux_len(packed: u32) -> u32 {
    return packed >> 20u;
}

fn root_load(from_b: bool, temp: u32) -> u32 {
    if (from_b) {
        return roots_b[temp];
    }
    return roots_a[temp];
}

fn root_store(to_b: bool, temp: u32, value: u32) {
    if (to_b) {
        roots_b[temp] = value;
    } else {
        roots_a[temp] = value;
    }
}

fn root_of(from_b: bool, temp: u32) -> u32 {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return temp;
    }
    return root_load(from_b, temp);
}

fn aux_eq(from_b: bool, left: u32, right: u32) -> bool {
    let ln = aux_len(left);
    let rn = aux_len(right);
    if (ln != rn) {
        return false;
    }
    let ls = aux_start(left);
    let rs = aux_start(right);
    for (var k = 0u; k < ln; k++) {
        if (root_of(from_b, aux[ls + k]) != root_of(from_b, aux[rs + k])) {
            return false;
        }
    }
    return true;
}

fn dominates(ancestor: u32, block: u32) -> bool {
    if (ancestor >= params.n_blocks || block >= params.n_blocks || params.dom_words == 0u) {
        return false;
    }
    let w = ancestor >> 5u;
    let bit = ancestor & 31u;
    return (dom[block * params.dom_words + w] & (1u << bit)) != 0u;
}

fn congruent(from_b: bool, earlier: u32, inst: u32) -> bool {
    let op = iword(inst, 0u);
    if (iword(earlier, 0u) != op || op == OP_NOP || op == OP_COPY) {
        return false;
    }
    if (iword(earlier, 4u) != iword(inst, 4u) || iword(earlier, 5u) != iword(inst, 5u)) {
        return false;
    }
    if (root_of(from_b, iword(earlier, 2u)) != root_of(from_b, iword(inst, 2u))) {
        return false;
    }
    if (root_of(from_b, iword(earlier, 3u)) != root_of(from_b, iword(inst, 3u))) {
        return false;
    }
    return aux_eq(from_b, iword(earlier, 7u), iword(inst, 7u));
}

fn find_phase(lane: u32) {
    for (var inst = lane; inst < params.n_inst; inst += 256u) {
        let dst = iword(inst, 1u);
        if (dst == NO_TEMP || dst >= params.n_temps) {
            continue;
        }
        let op = iword(inst, 0u);
        if (op == OP_COPY) {
            let src = iword(inst, 2u);
            if (src != NO_TEMP && src < params.n_temps) {
                root_store(true, dst, src);
            } else {
                root_store(true, dst, dst);
            }
            continue;
        }
        root_store(true, dst, dst);
    }
}

fn compress_phase(from_b: bool, lane: u32) {
    for (var temp = lane; temp < params.n_temps; temp += 256u) {
        let mid = root_load(from_b, temp);
        if (mid == NO_TEMP || mid >= params.n_temps) {
            root_store(!from_b, temp, temp);
            continue;
        }
        root_store(!from_b, temp, root_load(from_b, mid));
    }
}

fn copy_phase(from_b: bool, lane: u32) {
    for (var temp = lane; temp < params.n_temps; temp += 256u) {
        root_store(!from_b, temp, root_load(from_b, temp));
    }
}

fn link_one(from_b: bool, inst: u32) {
    let dst = iword(inst, 1u);
    let op = iword(inst, 0u);
    if (dst == NO_TEMP || dst >= params.n_temps) {
        return;
    }
    let to_b = !from_b;
    if (op == OP_NOP || op == OP_COPY || (iword(inst, 6u) & F_CSE) == 0u) {
        root_store(to_b, dst, root_of(from_b, dst));
        return;
    }
    if (op == 20u) {
        let packed = iword(inst, 7u);
        let n = aux_len(packed);
        let start = aux_start(packed);
        if (n > 0u) {
            let first = root_of(from_b, aux[start]);
            var same = true;
            for (var k = 1u; k < n; k++) {
                if (root_of(from_b, aux[start + k]) != first) {
                    same = false;
                }
            }
            if (same && first != dst && first != NO_TEMP) {
                root_store(to_b, dst, first);
                if (first != root_of(from_b, dst)) {
                    atomicAdd(&counters[1], 1u);
                    atomicAdd(&counters[3], 1u);
                }
                return;
            }
        }
    }
    let block = block_of[inst];
    var chosen = root_of(from_b, dst);
    for (var earlier = 0u; earlier < inst; earlier++) {
        if (!congruent(from_b, earlier, inst)) {
            continue;
        }
        if (!dominates(block_of[earlier], block)) {
            continue;
        }
        let cand = root_of(from_b, iword(earlier, 1u));
        if (cand != chosen) {
            atomicAdd(&counters[1], 1u);
            atomicAdd(&counters[3], 1u);
        }
        chosen = cand;
        break;
    }
    root_store(to_b, dst, chosen);
}

@compute @workgroup_size(256)
fn prepare_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    find_phase(lane);
    sync();
    var read_b = true;
    for (var step = 0u; step < 12u; step++) {
        compress_phase(read_b, lane);
        sync();
        read_b = !read_b;
    }
}

@compute @workgroup_size(256)
fn link_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    if (lane == 0u) {
        atomicStore(&counters[4], 0u);
    }
    sync();
    var read_b = true;
    for (var round = 0u; round < params.pad0; round++) {
        if (lane == 0u) {
            link_quiet = atomicLoad(&counters[4]);
        }
        sync();
        if (link_quiet == 1u) {
            break;
        }
        if (lane == 0u) {
            atomicStore(&counters[3], 0u);
        }
        sync();
        copy_phase(read_b, lane);
        sync();
        for (var inst = lane; inst < params.n_inst; inst += 256u) {
            link_one(read_b, inst);
        }
        sync();
        if (lane == 0u && atomicLoad(&counters[3]) == 0u) {
            atomicStore(&counters[4], 1u);
        }
        sync();
        read_b = !read_b;
        for (var step = 0u; step < 12u; step++) {
            compress_phase(read_b, lane);
            sync();
            read_b = !read_b;
        }
    }
    // Started in roots_b. Each completed round flips once. The host reads roots_b.
    if (!read_b) {
        copy_phase(read_b, lane);
    }
}

// Bitvector liveness and dead-code elimination, one workgroup.
// Live words for a block are [live_in | live_out], each `words` wide.
// Successors have higher block ids, so one reverse sweep writes the
// fixpoint into live_a. Binding 5 is per-lane scratch (256 × 32 words),
// not a second live set. DCE reads live_a.

const OP_NOP: u32 = 0u;
const NO_TEMP: u32 = 0xffffffffu;
const NO_BLOCK: u32 = 0xffffffffu;
const F_PURE: u32 = 1u;

struct Params {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    words: u32,
    exit_block: u32,
    result_temp: u32,
    n_aux: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inst_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> inst_out: array<u32>;
@group(0) @binding(3) var<storage, read> blocks: array<u32>;
@group(0) @binding(4) var<storage, read_write> live_a: array<u32>;
@group(0) @binding(5) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(6) var<storage, read> roots: array<u32>;
@group(0) @binding(7) var<storage, read> aux: array<u32>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_blocks == 0xffffffffu) {
        let mix = inst_in[0] + blocks[0] + live_a[0] + roots[0] + aux[0];
        inst_out[0] = mix;
        scratch[0] = mix;
        atomicStore(&counters[0], mix);
    }
}

fn sync() {
    storageBarrier();
    workgroupBarrier();
}

fn iword(inst: u32, lane: u32) -> u32 {
    return inst_in[inst * 8u + lane];
}

fn aux_start(packed: u32) -> u32 {
    return packed & 0x000fffffu;
}

fn aux_len(packed: u32) -> u32 {
    return packed >> 20u;
}

fn row(lane: u32, word: u32) -> u32 {
    return lane * 32u + word;
}

fn test_bit(lane: u32, temp: u32) -> bool {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return false;
    }
    let word = temp >> 5u;
    let bit = temp & 31u;
    return (scratch[row(lane, word)] & (1u << bit)) != 0u;
}

fn set_bit(lane: u32, temp: u32) {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return;
    }
    let word = temp >> 5u;
    let bit = temp & 31u;
    let index = row(lane, word);
    scratch[index] = scratch[index] | (1u << bit);
}

fn clear_bit(lane: u32, temp: u32) {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return;
    }
    let word = temp >> 5u;
    let bit = temp & 31u;
    let index = row(lane, word);
    scratch[index] = scratch[index] & ~(1u << bit);
}

fn add_uses(lane: u32, inst: u32) {
    set_bit(lane, iword(inst, 2u));
    set_bit(lane, iword(inst, 3u));
    let packed = iword(inst, 7u);
    let start = aux_start(packed);
    let len = aux_len(packed);
    for (var k = 0u; k < len; k++) {
        set_bit(lane, aux[start + k]);
    }
}

fn stride() -> u32 {
    return params.words * 2u;
}

fn clear_row(lane: u32) {
    for (var w = 0u; w < 32u; w++) {
        scratch[row(lane, w)] = 0u;
    }
}

fn live_one(lane: u32, block: u32) {
    clear_row(lane);
    let words = params.words;
    let n = blocks[block * 4u + 3u];
    let origin = blocks[block * 4u + 2u];
    var real = false;
    for (var slot = 0u; slot < n; slot++) {
        let at = origin + slot * 4u;
        if (at >= arrayLength(&blocks)) {
            continue;
        }
        let succ = blocks[at];
        if (succ == NO_BLOCK || succ >= params.n_blocks) {
            continue;
        }
        let base = succ * stride();
        if (base + words > arrayLength(&live_a)) {
            continue;
        }
        real = true;
        for (var w = 0u; w < words; w++) {
            let index = row(lane, w);
            scratch[index] = scratch[index] | live_a[base + w];
        }
    }
    if (!real && block == params.exit_block) {
        var seeded = params.result_temp;
        if (seeded != NO_TEMP && seeded < params.n_temps) {
            seeded = roots[seeded];
        }
        set_bit(lane, seeded);
    }
    let out_base = block * stride() + words;
    for (var w = 0u; w < words; w++) {
        live_a[out_base + w] = scratch[row(lane, w)];
    }
    let start = blocks[block * 4u];
    let count = blocks[block * 4u + 1u];
    if (count > 0u) {
        var k = count;
        loop {
            if (k == 0u) {
                break;
            }
            k = k - 1u;
            let inst = start + k;
            let op = iword(inst, 0u);
            if (op == OP_NOP) {
                continue;
            }
            let dst = iword(inst, 1u);
            let pure = (iword(inst, 6u) & F_PURE) != 0u;
            if (pure && !test_bit(lane, dst)) {
                continue;
            }
            clear_bit(lane, dst);
            add_uses(lane, inst);
        }
    }
    let in_base = block * stride();
    for (var w = 0u; w < words; w++) {
        live_a[in_base + w] = scratch[row(lane, w)];
    }
}

fn dce_one(lane: u32, block: u32) {
    let words = params.words;
    clear_row(lane);
    let out_base = block * stride() + words;
    for (var w = 0u; w < words; w++) {
        scratch[row(lane, w)] = live_a[out_base + w];
    }
    let start = blocks[block * 4u];
    let count = blocks[block * 4u + 1u];
    for (var n = 0u; n < count; n++) {
        let inst = start + n;
        let base = inst * 8u;
        for (var word = 0u; word < 8u; word++) {
            inst_out[base + word] = inst_in[base + word];
        }
    }
    if (count > 0u) {
        var k = count;
        loop {
            if (k == 0u) {
                break;
            }
            k = k - 1u;
            let inst = start + k;
            let op = iword(inst, 0u);
            if (op == OP_NOP) {
                continue;
            }
            let dst = iword(inst, 1u);
            let pure = (iword(inst, 6u) & F_PURE) != 0u;
            if (pure && !test_bit(lane, dst)) {
                inst_out[inst * 8u] = OP_NOP;
                inst_out[inst * 8u + 2u] = NO_TEMP;
                inst_out[inst * 8u + 3u] = NO_TEMP;
                inst_out[inst * 8u + 7u] = 0u;
                atomicAdd(&counters[2], 1u);
                continue;
            }
            clear_bit(lane, dst);
            add_uses(lane, inst);
        }
    }
}

// Lane 0 walks blocks from the exits backward. A barrier after each block
// publishes that block's live-in before its predecessors read it. DCE then
// runs one block per lane, each with its own scratch row.
@compute @workgroup_size(256)
fn live_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    if (lane == 0u) {
        atomicStore(&counters[3], 0u);
        atomicStore(&counters[5], 0u);
        atomicStore(&counters[7], 0u);
    }
    sync();
    if (params.words > 32u) {
        return;
    }
    var block = params.n_blocks;
    loop {
        if (block == 0u) {
            break;
        }
        block = block - 1u;
        if (lane == 0u) {
            live_one(0u, block);
        }
        sync();
    }
    if (lane == 0u) {
        atomicStore(&counters[5], 1u);
        atomicStore(&counters[7], 1u);
    }
    sync();
    for (var id = lane; id < params.n_blocks; id += 256u) {
        dce_one(lane, id);
    }
}

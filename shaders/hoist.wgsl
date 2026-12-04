// Hoist a pure operation computed on every incoming edge onto the phi that
// joins them, when that phi is the operation's only use. Use counts and the
// hoist share one workgroup; a barrier sits between them.

const OP_NOP: u32 = 0u;
const OP_CINT: u32 = 1u;
const OP_COPY: u32 = 2u;
const OP_UNIT: u32 = 11u;
const OP_STR: u32 = 13u;
const OP_CHAR: u32 = 14u;
const OP_REAL: u32 = 15u;
const OP_PHI: u32 = 20u;
const OP_BOOL: u32 = 23u;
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
@group(0) @binding(1) var<storage, read_write> insts: array<u32>;
@group(0) @binding(2) var<storage, read> roots: array<u32>;
@group(0) @binding(3) var<storage, read> blocks: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<u32>;
@group(0) @binding(5) var<storage, read> dom: array<u32>;
@group(0) @binding(6) var<storage, read_write> uses: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> defs: array<u32>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_temps == 0xffffffffu) {
        let mix = insts[0] + roots[0] + blocks[0] + aux[0] + dom[0] + defs[0];
        atomicStore(&uses[0], mix);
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

fn root_of(temp: u32) -> u32 {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return temp;
    }
    return roots[temp];
}

fn block_of_inst(inst: u32) -> u32 {
    for (var block = 0u; block < params.n_blocks; block++) {
        let start = blocks[block * 4u];
        let count = blocks[block * 4u + 1u];
        if (inst >= start && inst < start + count) {
            return block;
        }
    }
    return 0u;
}

fn dominates(ancestor: u32, block: u32) -> bool {
    if (ancestor >= params.n_blocks || block >= params.n_blocks) {
        return false;
    }
    let w = ancestor >> 5u;
    let bit = ancestor & 31u;
    return (dom[block * params.dom_words + w] & (1u << bit)) != 0u;
}

fn is_literal(op: u32) -> bool {
    return op == OP_CINT || op == OP_BOOL || op == OP_UNIT || op == OP_STR || op == OP_CHAR || op == OP_REAL;
}

fn literal_key(temp: u32) -> vec3<u32> {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return vec3<u32>(0u, 0u, 0u);
    }
    let def = defs[temp];
    if (def == NO_TEMP || def >= params.n_inst) {
        return vec3<u32>(0u, 0u, 0u);
    }
    let op = iword(def, 0u);
    if (!is_literal(op)) {
        return vec3<u32>(0u, 0u, 0u);
    }
    return vec3<u32>(op, iword(def, 4u), iword(def, 5u));
}

fn same_operand(left: u32, right: u32) -> bool {
    if (root_of(left) == root_of(right)) {
        return true;
    }
    let l = literal_key(left);
    let r = literal_key(right);
    return l.x != 0u && l.x == r.x && l.y == r.y && l.z == r.z;
}

fn aux_eq(left: u32, right: u32) -> bool {
    let ln = aux_len(left);
    let rn = aux_len(right);
    if (ln != rn) {
        return false;
    }
    let ls = aux_start(left);
    let rs = aux_start(right);
    for (var k = 0u; k < ln; k++) {
        if (!same_operand(aux[ls + k], aux[rs + k])) {
            return false;
        }
    }
    return true;
}

fn congruent(earlier: u32, inst: u32) -> bool {
    let op = iword(inst, 0u);
    if (iword(earlier, 0u) != op || op == OP_NOP || op == OP_COPY) {
        return false;
    }
    if (iword(earlier, 4u) != iword(inst, 4u) || iword(earlier, 5u) != iword(inst, 5u)) {
        return false;
    }
    if (!same_operand(iword(earlier, 2u), iword(inst, 2u))) {
        return false;
    }
    if (!same_operand(iword(earlier, 3u), iword(inst, 3u))) {
        return false;
    }
    return aux_eq(iword(earlier, 7u), iword(inst, 7u));
}

fn note(temp: u32) {
    if (temp != NO_TEMP && temp < params.n_temps) {
        atomicAdd(&uses[temp], 1u);
    }
}

fn operand_ok(temp: u32, phi_block: u32) -> bool {
    if (temp == NO_TEMP) {
        return true;
    }
    if (temp >= params.n_temps) {
        return false;
    }
    let def = defs[temp];
    if (def == NO_TEMP || def >= params.n_inst) {
        return true;
    }
    if (is_literal(iword(def, 0u))) {
        return true;
    }
    return dominates(block_of_inst(def), phi_block);
}

fn operands_ok(inst: u32, phi_block: u32) -> bool {
    if (!operand_ok(iword(inst, 2u), phi_block) || !operand_ok(iword(inst, 3u), phi_block)) {
        return false;
    }
    let packed = iword(inst, 7u);
    let start = aux_start(packed);
    let n = aux_len(packed);
    for (var k = 0u; k < n; k++) {
        if (!operand_ok(aux[start + k], phi_block)) {
            return false;
        }
    }
    return true;
}

fn write_nop(inst: u32) {
    let base = inst * 8u;
    insts[base] = OP_NOP;
    insts[base + 2u] = NO_TEMP;
    insts[base + 3u] = NO_TEMP;
    insts[base + 7u] = 0u;
}

fn hoist_one(inst: u32) {
    if (iword(inst, 0u) != OP_PHI) {
        return;
    }
    let dst = iword(inst, 1u);
    if (dst == NO_TEMP || dst >= params.n_temps) {
        return;
    }
    let packed = iword(inst, 7u);
    let n = aux_len(packed);
    let start = aux_start(packed);
    if (n < 2u) {
        return;
    }
    let first_temp = aux[start];
    if (first_temp >= params.n_temps) {
        return;
    }
    let rep = defs[first_temp];
    if (rep == NO_TEMP || rep >= params.n_inst) {
        return;
    }
    let op = iword(rep, 0u);
    if (op == OP_NOP || op == OP_COPY || (iword(rep, 6u) & F_CSE) == 0u) {
        return;
    }
    if (!operands_ok(rep, block_of_inst(inst))) {
        return;
    }
    for (var k = 0u; k < n; k++) {
        let temp = aux[start + k];
        if (temp >= params.n_temps) {
            return;
        }
        if (atomicLoad(&uses[temp]) != 1u) {
            return;
        }
        let def = defs[temp];
        if (def == NO_TEMP || def >= params.n_inst || !congruent(rep, def)) {
            return;
        }
    }
    let base = inst * 8u;
    let src_base = rep * 8u;
    for (var word = 0u; word < 8u; word++) {
        insts[base + word] = insts[src_base + word];
    }
    insts[base + 1u] = dst;
    for (var k = 0u; k < n; k++) {
        write_nop(defs[aux[start + k]]);
        atomicAdd(&counters[1], 1u);
    }
}

@compute @workgroup_size(256)
fn hoist_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    for (var inst = lane; inst < params.n_inst; inst += 256u) {
        if (iword(inst, 0u) == OP_NOP) {
            continue;
        }
        note(iword(inst, 2u));
        note(iword(inst, 3u));
        let packed = iword(inst, 7u);
        let start = aux_start(packed);
        let n = aux_len(packed);
        for (var k = 0u; k < n; k++) {
            note(aux[start + k]);
        }
    }
    sync();
    for (var inst = lane; inst < params.n_inst; inst += 256u) {
        hoist_one(inst);
    }
}

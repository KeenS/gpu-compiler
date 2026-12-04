// Dense sparse-conditional constant propagation, fused into one workgroup.
// One lattice cell per temporary and one executable bit per CFG edge.
// `params.rounds` is the round count. Round 0 reads lat_a and edge region 0.
// Apply reads whichever side the last round wrote, then rewrites instructions
// before it prunes successors.

const OP_NOP: u32 = 0u;
const OP_CINT: u32 = 1u;
const OP_COPY: u32 = 2u;
const OP_ADD: u32 = 3u;
const OP_SUB: u32 = 4u;
const OP_MUL: u32 = 5u;
const OP_NEG: u32 = 6u;
const OP_LOAD: u32 = 7u;
const OP_BRANCH: u32 = 19u;
const OP_PHI: u32 = 20u;
const OP_TEST: u32 = 21u;
const OP_BOOL: u32 = 23u;
const OP_SWITCH: u32 = 24u;
const NO_TEMP: u32 = 0xffffffffu;
const NO_BLOCK: u32 = 0xffffffffu;
const F_PURE: u32 = 1u;
const F_CSE: u32 = 2u;
const TEST_INT: u32 = 1u;
const TEST_DEFAULT: u32 = 7u;
const LAT_BOT: u32 = 0u;
const LAT_INT: u32 = 1u;
const LAT_TOP: u32 = 2u;
const LAT_BOOL: u32 = 3u;

struct Params {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    n_aux: u32,
    true_id: u32,
    false_id: u32,
    edge_stride: u32,
    rounds: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
var<workgroup> phase_stop: u32;
@group(0) @binding(1) var<storage, read_write> insts: array<u32>;
@group(0) @binding(2) var<storage, read> defs: array<u32>;
@group(0) @binding(3) var<storage, read_write> blocks: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<u32>;
@group(0) @binding(5) var<storage, read> block_of: array<u32>;
@group(0) @binding(6) var<storage, read_write> lat_a: array<u32>;
@group(0) @binding(7) var<storage, read_write> lat_b: array<u32>;
// [8 counters | edge region 0 | edge region 1 | reachability]
@group(0) @binding(8) var<storage, read_write> flow: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_temps == 0xffffffffu) {
        let mix = insts[0] + defs[0] + blocks[0] + aux[0] + block_of[0] + lat_a[0];
        lat_b[0] = mix;
        atomicStore(&flow[0], mix);
    }
}

fn sync() {
    storageBarrier();
    workgroupBarrier();
}

fn edge_base(region: u32) -> u32 {
    return 8u + region * params.n_blocks * params.edge_stride;
}

fn reach_base() -> u32 {
    return 8u + params.n_blocks * params.edge_stride * 2u;
}

fn region_of(from_b: bool) -> u32 {
    return select(0u, 1u, from_b);
}

fn lat_load(from_b: bool, temp: u32) -> vec3<u32> {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    let base = temp * 4u;
    if (from_b) {
        return vec3<u32>(lat_b[base], lat_b[base + 1u], lat_b[base + 2u]);
    }
    return vec3<u32>(lat_a[base], lat_a[base + 1u], lat_a[base + 2u]);
}

fn lat_store(to_b: bool, temp: u32, cell: vec3<u32>) {
    let base = temp * 4u;
    if (to_b) {
        lat_b[base] = cell.x;
        lat_b[base + 1u] = cell.y;
        lat_b[base + 2u] = cell.z;
        lat_b[base + 3u] = 0u;
    } else {
        lat_a[base] = cell.x;
        lat_a[base + 1u] = cell.y;
        lat_a[base + 2u] = cell.z;
        lat_a[base + 3u] = 0u;
    }
}

fn edge_load(region: u32, block: u32, lane: u32) -> u32 {
    return atomicLoad(&flow[edge_base(region) + block * params.edge_stride + lane]);
}

fn edge_n(block: u32) -> u32 {
    return blocks[block * 4u + 3u];
}

fn edge_at(block: u32, lane: u32) -> u32 {
    return blocks[block * 4u + 2u] + lane * 4u;
}

fn succ_id(block: u32, lane: u32) -> u32 {
    if (lane >= edge_n(block)) {
        return NO_BLOCK;
    }
    let at = edge_at(block, lane);
    if (at >= arrayLength(&blocks)) {
        return NO_BLOCK;
    }
    return blocks[at];
}

fn edge_tag(block: u32, lane: u32) -> vec3<u32> {
    if (lane >= edge_n(block)) {
        return vec3<u32>(0u, 0u, 0u);
    }
    let at = edge_at(block, lane);
    if (at + 3u >= arrayLength(&blocks)) {
        return vec3<u32>(0u, 0u, 0u);
    }
    return vec3<u32>(blocks[at + 1u], blocks[at + 2u], blocks[at + 3u]);
}

fn write_succ(block: u32, lane: u32, succ: u32) {
    if (lane >= edge_n(block)) {
        return;
    }
    let at = edge_at(block, lane);
    if (at < arrayLength(&blocks)) {
        blocks[at] = succ;
    }
}

fn fits_i32(lo: u32, hi: u32) -> bool {
    return (hi == 0u && lo <= 0x7fffffffu) || (hi == 0xffffffffu && (lo & 0x80000000u) != 0u);
}

fn extend(value: i32) -> vec2<u32> {
    let lo = bitcast<u32>(value);
    if (value < 0) {
        return vec2<u32>(lo, 0xffffffffu);
    }
    return vec2<u32>(lo, 0u);
}

fn checked_add(x: i32, y: i32) -> vec2<i32> {
    let xu = bitcast<u32>(x);
    let yu = bitcast<u32>(y);
    let su = xu + yu;
    let sx = xu >> 31u;
    let sy = yu >> 31u;
    let ss = su >> 31u;
    if (sx == sy && sx != ss) {
        return vec2<i32>(0, 0);
    }
    return vec2<i32>(1, bitcast<i32>(su));
}

fn checked_neg(x: i32) -> vec2<i32> {
    if (x == bitcast<i32>(0x80000000u)) {
        return vec2<i32>(0, 0);
    }
    return vec2<i32>(1, -x);
}

fn checked_mul(x: i32, y: i32) -> vec2<i32> {
    if (x == 0 || y == 0) {
        return vec2<i32>(1, 0);
    }
    if (x == 1) {
        return vec2<i32>(1, y);
    }
    if (y == 1) {
        return vec2<i32>(1, x);
    }
    let min_i = bitcast<i32>(0x80000000u);
    if ((x == min_i && y == -1) || (y == min_i && x == -1)) {
        return vec2<i32>(0, 0);
    }
    let p = x * y;
    if (x != -1 && p / x != y) {
        return vec2<i32>(0, 0);
    }
    if (y != -1 && p / y != x) {
        return vec2<i32>(0, 0);
    }
    return vec2<i32>(1, p);
}

fn meet(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    if (a.x == LAT_BOT) {
        return b;
    }
    if (b.x == LAT_BOT) {
        return a;
    }
    if (a.x == LAT_TOP || b.x == LAT_TOP || a.x != b.x || a.y != b.y || a.z != b.z) {
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    return a;
}

fn as_int(cell: vec3<u32>) -> vec2<i32> {
    if (cell.x == LAT_INT && fits_i32(cell.y, cell.z)) {
        return vec2<i32>(1, bitcast<i32>(cell.y));
    }
    return vec2<i32>(0, 0);
}

fn fold_bin(op: u32, x: i32, y: i32) -> vec3<u32> {
    var folded = vec2<i32>(0, 0);
    if (op == OP_ADD) {
        folded = checked_add(x, y);
    } else if (op == OP_SUB) {
        let neg = checked_neg(y);
        if (neg.x == 1) {
            folded = checked_add(x, neg.y);
        }
    } else {
        folded = checked_mul(x, y);
    }
    if (folded.x == 0) {
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    let bits = extend(folded.y);
    return vec3<u32>(LAT_INT, bits.x, bits.y);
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

fn block_control(block: u32) -> vec2<u32> {
    let start = blocks[block * 4u];
    let count = blocks[block * 4u + 1u];
    var found = NO_TEMP;
    var op = 0u;
    for (var k = 0u; k < count; k++) {
        let inst = start + k;
        let kind = iword(inst, 0u);
        if (kind == OP_BRANCH || kind == OP_SWITCH) {
            found = inst;
            op = kind;
        }
    }
    return vec2<u32>(found, op);
}

fn eval_phi(from_b: bool, inst: u32) -> vec3<u32> {
    let block = block_of[inst];
    let packed = iword(inst, 7u);
    let n = aux_len(packed);
    let start = aux_start(packed);
    let region = region_of(from_b);
    var acc = vec3<u32>(LAT_BOT, 0u, 0u);
    var any = false;
    var seen = 0u;
    for (var p = 0u; p < params.n_blocks; p++) {
        let slots = edge_n(p);
        for (var slot = 0u; slot < slots; slot++) {
            if (succ_id(p, slot) != block) {
                continue;
            }
            if (seen < n && edge_load(region, p, slot) == 1u) {
                any = true;
                acc = meet(acc, lat_load(from_b, aux[start + seen]));
            }
            seen = seen + 1u;
        }
    }
    if (!any || seen != n) {
        if (!any) {
            return vec3<u32>(LAT_BOT, 0u, 0u);
        }
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    return acc;
}

fn eval_inst(from_b: bool, inst: u32) -> vec3<u32> {
    let op = iword(inst, 0u);
    let a = iword(inst, 2u);
    let b = iword(inst, 3u);
    let lo = iword(inst, 4u);
    let hi = iword(inst, 5u);
    if (op == OP_CINT) {
        return vec3<u32>(LAT_INT, lo, hi);
    }
    if (op == OP_BOOL) {
        return vec3<u32>(LAT_BOOL, lo, 0u);
    }
    if (op == OP_COPY) {
        return lat_load(from_b, a);
    }
    if (op == OP_PHI) {
        return eval_phi(from_b, inst);
    }
    if (op == OP_LOAD) {
        if (lo == params.true_id && params.true_id != NO_TEMP) {
            return vec3<u32>(LAT_BOOL, 1u, 0u);
        }
        if (lo == params.false_id && params.false_id != NO_TEMP) {
            return vec3<u32>(LAT_BOOL, 0u, 0u);
        }
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    if (op == OP_NEG) {
        let src = lat_load(from_b, a);
        if (src.x == LAT_BOT) {
            return src;
        }
        let bits = as_int(src);
        if (bits.x == 0) {
            return vec3<u32>(LAT_TOP, 0u, 0u);
        }
        let neg = checked_neg(bits.y);
        if (neg.x == 0) {
            return vec3<u32>(LAT_TOP, 0u, 0u);
        }
        let wide = extend(neg.y);
        return vec3<u32>(LAT_INT, wide.x, wide.y);
    }
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL) {
        let lhs = lat_load(from_b, a);
        let rhs = lat_load(from_b, b);
        if (lhs.x == LAT_BOT || rhs.x == LAT_BOT) {
            return vec3<u32>(LAT_BOT, 0u, 0u);
        }
        let x = as_int(lhs);
        let y = as_int(rhs);
        if (x.x == 0 || y.x == 0) {
            return vec3<u32>(LAT_TOP, 0u, 0u);
        }
        return fold_bin(op, x.y, y.y);
    }
    if (op == OP_TEST && b == TEST_INT) {
        let src = lat_load(from_b, a);
        if (src.x == LAT_BOT) {
            return src;
        }
        if (src.x == LAT_INT) {
            let yes = select(0u, 1u, src.y == lo && src.z == hi);
            return vec3<u32>(LAT_BOOL, yes, 0u);
        }
        return vec3<u32>(LAT_TOP, 0u, 0u);
    }
    return vec3<u32>(LAT_TOP, 0u, 0u);
}

fn write_lat(from_b: bool, temp: u32, cell: vec3<u32>) {
    let old = lat_load(from_b, temp);
    if (old.x != cell.x || old.y != cell.y || old.z != cell.z) {
        atomicAdd(&flow[0], 1u);
    }
    lat_store(!from_b, temp, cell);
}

fn settled() -> bool {
    return atomicLoad(&flow[1]) == 1u;
}

fn reach_one(from_b: bool, block: u32) {
    if (settled()) {
        return;
    }
    let region = region_of(from_b);
    var on = 0u;
    if (block == 0u) {
        on = 1u;
    }
    for (var p = 0u; p < params.n_blocks; p++) {
        let slots = edge_n(p);
        for (var slot = 0u; slot < slots; slot++) {
            if (succ_id(p, slot) == block && edge_load(region, p, slot) == 1u) {
                on = 1u;
            }
        }
    }
    atomicStore(&flow[reach_base() + block], on);
}

fn eval_one(from_b: bool, temp: u32) {
    if (settled()) {
        lat_store(!from_b, temp, lat_load(from_b, temp));
        return;
    }
    let def = defs[temp];
    if (def == NO_TEMP || def >= params.n_inst) {
        write_lat(from_b, temp, vec3<u32>(LAT_TOP, 0u, 0u));
        return;
    }
    let block = block_of[def];
    if (atomicLoad(&flow[reach_base() + block]) == 0u) {
        write_lat(from_b, temp, vec3<u32>(LAT_BOT, 0u, 0u));
        return;
    }
    write_lat(from_b, temp, eval_inst(from_b, def));
}

fn switch_matched(block: u32, lo: u32, hi: u32) -> bool {
    let n = min(edge_n(block), params.edge_stride);
    var matched = false;
    for (var lane = 0u; lane < n; lane++) {
        let tag = edge_tag(block, lane);
        if (tag.x == TEST_INT && tag.y == lo && tag.z == hi && succ_id(block, lane) != NO_BLOCK) {
            matched = true;
        }
    }
    return matched;
}

fn edge_bit(from_b: bool, block: u32, lane: u32, ctrl: vec2<u32>, reached: bool, matched: bool) -> u32 {
    if (!reached || lane >= min(edge_n(block), params.edge_stride)) {
        return 0u;
    }
    let succ = succ_id(block, lane);
    if (ctrl.x == NO_TEMP) {
        return select(0u, 1u, succ != NO_BLOCK);
    }
    if (ctrl.y == OP_BRANCH) {
        let cond = lat_load(!from_b, iword(ctrl.x, 2u));
        if (cond.x == LAT_BOOL && cond.y == 1u) {
            if (lane == 0u && succ != NO_BLOCK) {
                return 1u;
            }
            return 0u;
        }
        if (cond.x == LAT_BOOL && cond.y == 0u) {
            if (lane == 1u && succ != NO_BLOCK) {
                return 1u;
            }
            return 0u;
        }
        if (cond.x != LAT_BOT && lane < 2u && succ != NO_BLOCK) {
            return 1u;
        }
        return 0u;
    }
    let cell = lat_load(!from_b, iword(ctrl.x, 2u));
    if (cell.x == LAT_BOT) {
        return 0u;
    }
    if (cell.x == LAT_INT) {
        let tag = edge_tag(block, lane);
        if (matched) {
            if (tag.x == TEST_INT && tag.y == cell.y && tag.z == cell.z && succ != NO_BLOCK) {
                return 1u;
            }
            return 0u;
        }
        if (tag.x == TEST_DEFAULT && succ != NO_BLOCK) {
            return 1u;
        }
        return 0u;
    }
    return select(0u, 1u, succ != NO_BLOCK);
}

fn edge_one(from_b: bool, block: u32) {
    let src = region_of(from_b);
    let dst = 1u - src;
    let stride = params.edge_stride;
    let base = edge_base(dst) + block * stride;
    if (settled()) {
        for (var lane = 0u; lane < stride; lane++) {
            atomicStore(&flow[base + lane], edge_load(src, block, lane));
        }
        return;
    }
    let reached = atomicLoad(&flow[reach_base() + block]) == 1u;
    let ctrl = block_control(block);
    var matched = false;
    if (reached && ctrl.x != NO_TEMP && ctrl.y == OP_SWITCH) {
        let cell = lat_load(!from_b, iword(ctrl.x, 2u));
        if (cell.x == LAT_INT) {
            matched = switch_matched(block, cell.y, cell.z);
        }
    }
    var dirty = false;
    for (var lane = 0u; lane < stride; lane++) {
        let bit = edge_bit(from_b, block, lane, ctrl, reached, matched);
        if (edge_load(src, block, lane) != bit) {
            dirty = true;
        }
        atomicStore(&flow[base + lane], bit);
    }
    if (dirty) {
        atomicAdd(&flow[0], 1u);
    }
}

fn end_round() {
    if (settled()) {
        return;
    }
    if (atomicLoad(&flow[0]) == 0u) {
        atomicStore(&flow[1], 1u);
    } else {
        atomicStore(&flow[0], 0u);
    }
}

fn reach_of(block: u32) -> u32 {
    return atomicLoad(&flow[reach_base() + block]);
}

fn write_nop(inst: u32) {
    let base = inst * 8u;
    insts[base] = OP_NOP;
    insts[base + 2u] = NO_TEMP;
    insts[base + 3u] = NO_TEMP;
    insts[base + 7u] = 0u;
}

fn write_cint(inst: u32, dst: u32, lo: u32, hi: u32) {
    let base = inst * 8u;
    insts[base] = OP_CINT;
    insts[base + 1u] = dst;
    insts[base + 2u] = NO_TEMP;
    insts[base + 3u] = NO_TEMP;
    insts[base + 4u] = lo;
    insts[base + 5u] = hi;
    insts[base + 6u] = F_PURE | F_CSE;
    insts[base + 7u] = 0u;
}

fn write_bool(inst: u32, dst: u32, bit: u32) {
    let base = inst * 8u;
    insts[base] = OP_BOOL;
    insts[base + 1u] = dst;
    insts[base + 2u] = NO_TEMP;
    insts[base + 3u] = NO_TEMP;
    insts[base + 4u] = bit;
    insts[base + 5u] = 0u;
    insts[base + 6u] = F_PURE | F_CSE;
    insts[base + 7u] = 0u;
}

fn write_copy(inst: u32, dst: u32, src: u32) {
    let base = inst * 8u;
    insts[base] = OP_COPY;
    insts[base + 1u] = dst;
    insts[base + 2u] = src;
    insts[base + 3u] = NO_TEMP;
    insts[base + 4u] = 0u;
    insts[base + 5u] = 0u;
    insts[base + 6u] = F_PURE | F_CSE;
    insts[base + 7u] = 0u;
}

fn same_cint(inst: u32, dst: u32, lo: u32, hi: u32) -> bool {
    return iword(inst, 0u) == OP_CINT && iword(inst, 1u) == dst && iword(inst, 4u) == lo && iword(inst, 5u) == hi;
}

fn same_bool(inst: u32, dst: u32, bit: u32) -> bool {
    return iword(inst, 0u) == OP_BOOL && iword(inst, 1u) == dst && iword(inst, 4u) == bit;
}

fn apply_inst(from_b: bool, inst: u32) {
    if (!settled()) {
        return;
    }
    let block = block_of[inst];
    let region = region_of(from_b);
    if (reach_of(block) == 0u) {
        if (iword(inst, 0u) != OP_NOP) {
            write_nop(inst);
        }
        return;
    }
    let op = iword(inst, 0u);
    if (op == OP_BRANCH) {
        var e0 = 0u;
        var e1 = 0u;
        if (params.edge_stride > 0u) {
            e0 = edge_load(region, block, 0u);
        }
        if (params.edge_stride > 1u) {
            e1 = edge_load(region, block, 1u);
        }
        var mode = 2u;
        if (e0 == 1u && e1 == 0u) {
            mode = 0u;
        } else if (e0 == 0u && e1 == 1u) {
            mode = 1u;
        }
        insts[inst * 8u + 3u] = mode;
        return;
    }
    if (op == OP_SWITCH) {
        var live = NO_TEMP;
        var count = 0u;
        let slots = edge_n(block);
        for (var slot = 0u; slot < slots; slot++) {
            if (edge_load(region, block, slot) == 1u) {
                live = slot;
                count = count + 1u;
            }
        }
        insts[inst * 8u + 4u] = select(NO_TEMP, live, count == 1u);
        return;
    }
    let dst = iword(inst, 1u);
    if (dst == NO_TEMP || dst >= params.n_temps) {
        return;
    }
    let cell = lat_load(from_b, dst);
    if (cell.x == LAT_INT) {
        if (!same_cint(inst, dst, cell.y, cell.z)) {
            write_cint(inst, dst, cell.y, cell.z);
        }
        return;
    }
    if (cell.x == LAT_BOOL) {
        if (!same_bool(inst, dst, cell.y)) {
            write_bool(inst, dst, cell.y);
        }
        return;
    }
    if (op != OP_PHI) {
        return;
    }
    let packed = iword(inst, 7u);
    let n = aux_len(packed);
    let start = aux_start(packed);
    var live = NO_TEMP;
    var count = 0u;
    var seen = 0u;
    for (var p = 0u; p < params.n_blocks; p++) {
        let slots = edge_n(p);
        for (var slot = 0u; slot < slots; slot++) {
            if (succ_id(p, slot) != block) {
                continue;
            }
            if (seen < n && edge_load(region, p, slot) == 1u) {
                let operand = aux[start + seen];
                if (count == 0u) {
                    live = operand;
                } else if (operand != live) {
                    live = NO_TEMP;
                }
                count = count + 1u;
            }
            seen = seen + 1u;
        }
    }
    if (seen == n && count > 0u && live != NO_TEMP) {
        write_copy(inst, dst, live);
    }
}

fn apply_cfg(from_b: bool, block: u32) {
    if (!settled()) {
        return;
    }
    let region = region_of(from_b);
    let slots = edge_n(block);
    let dead = reach_of(block) == 0u;
    for (var slot = 0u; slot < slots; slot++) {
        if (dead || edge_load(region, block, slot) == 0u) {
            write_succ(block, slot, NO_BLOCK);
        }
    }
}

@compute @workgroup_size(256)
fn sccp_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    var read_b = false;
    for (var round = 0u; round < params.rounds; round++) {
        if (lane == 0u) {
            phase_stop = select(0u, 1u, settled());
        }
        sync();
        // The confirming round already wrote the fixpoint. Apply reads read_b.
        if (phase_stop == 1u) {
            break;
        }
        for (var block = lane; block < params.n_blocks; block += 256u) {
            reach_one(read_b, block);
        }
        sync();
        for (var temp = lane; temp < params.n_temps; temp += 256u) {
            eval_one(read_b, temp);
        }
        sync();
        for (var block = lane; block < params.n_blocks; block += 256u) {
            edge_one(read_b, block);
        }
        sync();
        if (lane == 0u) {
            end_round();
        }
        sync();
        read_b = !read_b;
    }
    for (var inst = lane; inst < params.n_inst; inst += 256u) {
        apply_inst(read_b, inst);
    }
    sync();
    for (var block = lane; block < params.n_blocks; block += 256u) {
        apply_cfg(read_b, block);
    }
}

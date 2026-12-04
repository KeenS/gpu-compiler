// Arithmetic peephole, fused into one workgroup.
// Each round reads one instruction buffer and writes the other. The loop
// stops once a round folds nothing. The fixpoint is then copied into inst_b,
// which is the buffer the host reads. Add and mul operands are ordered by
// temporary id so `x + 1` and `1 + x` share a value number.

const OP_NOP: u32 = 0u;
const OP_CINT: u32 = 1u;
const OP_COPY: u32 = 2u;
const OP_ADD: u32 = 3u;
const OP_SUB: u32 = 4u;
const OP_MUL: u32 = 5u;
const OP_NEG: u32 = 6u;
const NO_TEMP: u32 = 0xffffffffu;
const F_PURE: u32 = 1u;
const F_CSE: u32 = 2u;

struct Params {
    n_inst: u32,
    n_temps: u32,
    n_aux: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> inst_a: array<u32>;
@group(0) @binding(2) var<storage, read_write> inst_b: array<u32>;
@group(0) @binding(3) var<storage, read> defs: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
var<workgroup> phase_stop: u32;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_temps == 0xffffffffu) {
        inst_b[0] = inst_a[0] + defs[0];
        atomicStore(&counters[0], inst_b[0]);
    }
}

fn sync() {
    storageBarrier();
    workgroupBarrier();
}

fn word_at(from_b: bool, inst: u32, lane: u32) -> u32 {
    let index = inst * 8u + lane;
    if (from_b) {
        return inst_b[index];
    }
    return inst_a[index];
}

fn store_at(to_b: bool, index: u32, value: u32) {
    if (to_b) {
        inst_b[index] = value;
    } else {
        inst_a[index] = value;
    }
}

fn fits_i32(lo: u32, hi: u32) -> bool {
    return (hi == 0u && lo <= 0x7fffffffu) || (hi == 0xffffffffu && (lo & 0x80000000u) != 0u);
}

fn is_zero(lo: u32, hi: u32) -> bool {
    return lo == 0u && hi == 0u;
}

fn is_one(lo: u32, hi: u32) -> bool {
    return lo == 1u && hi == 0u;
}

fn const_of(from_b: bool, temp: u32) -> vec3<u32> {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return vec3<u32>(0u, 0u, 0u);
    }
    let def = defs[temp];
    if (def == NO_TEMP || def >= params.n_inst) {
        return vec3<u32>(0u, 0u, 0u);
    }
    if (word_at(from_b, def, 0u) != OP_CINT) {
        return vec3<u32>(0u, 0u, 0u);
    }
    return vec3<u32>(1u, word_at(from_b, def, 4u), word_at(from_b, def, 5u));
}

fn write_copy(to_b: bool, base: u32, dst: u32, src: u32) {
    store_at(to_b, base, OP_COPY);
    store_at(to_b, base + 1u, dst);
    store_at(to_b, base + 2u, src);
    store_at(to_b, base + 3u, NO_TEMP);
    store_at(to_b, base + 4u, 0u);
    store_at(to_b, base + 5u, 0u);
    store_at(to_b, base + 6u, F_PURE | F_CSE);
    store_at(to_b, base + 7u, 0u);
}

fn write_cint(to_b: bool, base: u32, dst: u32, lo: u32, hi: u32) {
    store_at(to_b, base, OP_CINT);
    store_at(to_b, base + 1u, dst);
    store_at(to_b, base + 2u, NO_TEMP);
    store_at(to_b, base + 3u, NO_TEMP);
    store_at(to_b, base + 4u, lo);
    store_at(to_b, base + 5u, hi);
    store_at(to_b, base + 6u, F_PURE | F_CSE);
    store_at(to_b, base + 7u, 0u);
}

fn copy_inst(from_b: bool, to_b: bool, inst: u32) {
    let base = inst * 8u;
    for (var lane = 0u; lane < 8u; lane++) {
        store_at(to_b, base + lane, word_at(from_b, inst, lane));
    }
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

fn extend(value: i32) -> vec2<u32> {
    let lo = bitcast<u32>(value);
    if (value < 0) {
        return vec2<u32>(lo, 0xffffffffu);
    }
    return vec2<u32>(lo, 0u);
}

fn fold_one(from_b: bool, inst: u32) {
    let to_b = !from_b;
    let base = inst * 8u;
    let op = word_at(from_b, inst, 0u);
    let dst = word_at(from_b, inst, 1u);
    let a = word_at(from_b, inst, 2u);
    let b = word_at(from_b, inst, 3u);
    if (op == OP_SUB && a == b && a != NO_TEMP) {
        write_cint(to_b, base, dst, 0u, 0u);
        atomicAdd(&counters[0], 1u);
        atomicAdd(&counters[3], 1u);
        return;
    }
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL) {
        let ca = const_of(from_b, a);
        let cb = const_of(from_b, b);
        if (op != OP_MUL && cb.x == 1u && is_zero(cb.y, cb.z)) {
            write_copy(to_b, base, dst, a);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
        if (op == OP_ADD && ca.x == 1u && is_zero(ca.y, ca.z)) {
            write_copy(to_b, base, dst, b);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
        if (op == OP_MUL && ((ca.x == 1u && is_zero(ca.y, ca.z)) || (cb.x == 1u && is_zero(cb.y, cb.z)))) {
            write_cint(to_b, base, dst, 0u, 0u);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
        if (op == OP_MUL && ca.x == 1u && is_one(ca.y, ca.z)) {
            write_copy(to_b, base, dst, b);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
        if (op == OP_MUL && cb.x == 1u && is_one(cb.y, cb.z)) {
            write_copy(to_b, base, dst, a);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
        if (ca.x == 1u && cb.x == 1u && fits_i32(ca.y, ca.z) && fits_i32(cb.y, cb.z)) {
            let x = bitcast<i32>(ca.y);
            let y = bitcast<i32>(cb.y);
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
            if (folded.x == 1) {
                let bits = extend(folded.y);
                write_cint(to_b, base, dst, bits.x, bits.y);
                atomicAdd(&counters[0], 1u);
                atomicAdd(&counters[3], 1u);
                return;
            }
        }
        if ((op == OP_ADD || op == OP_MUL) && a != NO_TEMP && b != NO_TEMP && a > b) {
            copy_inst(from_b, to_b, inst);
            store_at(to_b, base + 2u, b);
            store_at(to_b, base + 3u, a);
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[3], 1u);
            return;
        }
    }
    if (op == OP_NEG) {
        let ca = const_of(from_b, a);
        if (ca.x == 1u && fits_i32(ca.y, ca.z)) {
            let neg = checked_neg(bitcast<i32>(ca.y));
            if (neg.x == 1) {
                let bits = extend(neg.y);
                write_cint(to_b, base, dst, bits.x, bits.y);
                atomicAdd(&counters[0], 1u);
                atomicAdd(&counters[3], 1u);
                return;
            }
        }
    }
    copy_inst(from_b, to_b, inst);
}

fn peep_end() {
    if (atomicLoad(&counters[7]) == 1u) {
        return;
    }
    if (atomicLoad(&counters[3]) == 0u) {
        atomicStore(&counters[7], 1u);
    } else {
        atomicStore(&counters[3], 0u);
    }
}

@compute @workgroup_size(256)
fn peephole_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    var read_b = false;
    for (var round = 0u; round < params.pad; round++) {
        if (lane == 0u) {
            phase_stop = select(0u, 1u, atomicLoad(&counters[7]) == 1u);
        }
        sync();
        if (phase_stop == 1u) {
            break;
        }
        for (var inst = lane; inst < params.n_inst; inst += 256u) {
            fold_one(read_b, inst);
        }
        sync();
        if (lane == 0u) {
            peep_end();
        }
        sync();
        read_b = !read_b;
    }
    // The host always reads inst_b.
    if (!read_b) {
        for (var inst = lane; inst < params.n_inst; inst += 256u) {
            copy_inst(false, true, inst);
        }
    }
}

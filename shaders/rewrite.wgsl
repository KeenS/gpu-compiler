// Rewrite operands to value-number roots and drop duplicate definitions.
// Aux temps and instructions do not read each other's output, so one
// workgroup walks both.

const OP_NOP: u32 = 0u;
const OP_COPY: u32 = 2u;
const NO_TEMP: u32 = 0xffffffffu;
const F_CSE: u32 = 2u;

struct Params {
    n_inst: u32,
    n_temps: u32,
    n_aux: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inst_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> inst_out: array<u32>;
@group(0) @binding(3) var<storage, read> roots: array<u32>;
@group(0) @binding(4) var<storage, read> aux_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> aux_out: array<u32>;
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.n_temps == 0xffffffffu) {
        let mix = inst_in[0] + roots[0] + aux_in[0];
        inst_out[0] = mix;
        aux_out[0] = mix;
        atomicStore(&counters[0], mix);
    }
}

fn rooted(temp: u32) -> u32 {
    if (temp == NO_TEMP || temp >= params.n_temps) {
        return temp;
    }
    return roots[temp];
}

@compute @workgroup_size(256)
fn rewrite_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    for (var index = lane; index < params.n_aux; index += 256u) {
        aux_out[index] = rooted(aux_in[index]);
    }
    for (var inst = lane; inst < params.n_inst; inst += 256u) {
        let base = inst * 8u;
        for (var word = 0u; word < 8u; word++) {
            inst_out[base + word] = inst_in[base + word];
        }
        let op = inst_in[base];
        let dst = inst_in[base + 1u];
        if (op == OP_NOP) {
            continue;
        }
        inst_out[base + 2u] = rooted(inst_in[base + 2u]);
        inst_out[base + 3u] = rooted(inst_in[base + 3u]);
        let flags = inst_in[base + 6u];
        let drop_copy = op == OP_COPY;
        let drop_dup = (flags & F_CSE) != 0u && dst != NO_TEMP && dst < params.n_temps && roots[dst] != dst;
        if (drop_copy || drop_dup) {
            inst_out[base] = OP_NOP;
            inst_out[base + 2u] = NO_TEMP;
            inst_out[base + 3u] = NO_TEMP;
            inst_out[base + 7u] = 0u;
        }
    }
}

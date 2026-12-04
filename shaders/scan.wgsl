// Inclusive pack of kept instructions.
// One invocation walks the block. A workgroup-wide Hillis–Steele exchange
// stored a 32-word window 12 counts low on RADV, so the fused pack does not
// use that exchange. The result still lands in scan_a; the host reads that
// buffer for the kept count.

struct Params {
    n_inst: u32,
    offset: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> keep: array<u32>;
@group(0) @binding(2) var<storage, read_write> scan_a: array<u32>;
@group(0) @binding(3) var<storage, read_write> scan_b: array<u32>;
@group(0) @binding(4) var<storage, read> inst_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> packed: array<u32>;

fn keep_bindings() {
    if (params.n_inst == 0xffffffffu && params.offset == 0xffffffffu) {
        scan_b[0] = keep[0] + scan_a[0] + inst_in[0];
        packed[0] = scan_b[0];
    }
}

@compute @workgroup_size(256)
fn scan_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    if (lid.x != 0u) {
        return;
    }
    var sum = 0u;
    for (var i = 0u; i < params.n_inst; i++) {
        let bit = select(0u, 1u, inst_in[i * 8u] != 0u);
        keep[i] = bit;
        if (bit == 1u) {
            let dst = sum * 8u;
            let src = i * 8u;
            for (var word = 0u; word < 8u; word++) {
                packed[dst + word] = inst_in[src + word];
            }
            sum = sum + 1u;
        }
        scan_a[i] = sum;
    }
}

// Bottom-up free-set propagation. Each node is
// (use bits, bind bits, edge start, edge count) with a fixed width of 16 words.
// A level is independent: children sit on strictly lower levels.

const WORDS: u32 = 16u;

struct Params {
    n_nodes: u32,
    n_edges: u32,
    level: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<u32>;
@group(0) @binding(3) var<storage, read> levels: array<u32>;
@group(0) @binding(4) var<storage, read_write> frees: array<u32>;

fn keep_bindings() {
    if (params.n_nodes == 0xffffffffu && params.level == 0xffffffffu) {
        frees[0] = nodes[0] + edges[0] + levels[0];
    }
}

@compute @workgroup_size(256)
fn free_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let i = gid.x;
    if (i >= params.n_nodes || levels[i] != params.level) {
        return;
    }
    let stride = WORDS * 2u + 2u;
    let base = i * stride;
    for (var w = 0u; w < WORDS; w++) {
        frees[i * WORDS + w] = nodes[base + w];
    }
    let estart = nodes[base + WORDS * 2u];
    let ecount = nodes[base + WORDS * 2u + 1u];
    for (var e = 0u; e < ecount; e++) {
        let child = edges[estart + e];
        for (var w = 0u; w < WORDS; w++) {
            frees[i * WORDS + w] = frees[i * WORDS + w] | frees[child * WORDS + w];
        }
    }
    for (var w = 0u; w < WORDS; w++) {
        frees[i * WORDS + w] = frees[i * WORDS + w] & ~nodes[base + WORDS + w];
    }
}

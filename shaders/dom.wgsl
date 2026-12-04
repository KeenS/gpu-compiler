// Dominators in one forward pass, one workgroup.
// Every successor has a higher block id, so a block's predecessors are
// already final when that block runs. Each lane holds one word in a scalar.
// The fixpoint is always dom_a. dom_b stays bound so the group layout matches.

struct Params {
    n_blocks: u32,
    words: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> blocks: array<u32>;
@group(0) @binding(2) var<storage, read_write> dom_a: array<u32>;
@group(0) @binding(3) var<storage, read_write> dom_b: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_blocks == 0xffffffffu) {
        let mix = blocks[0] + dom_a[0];
        dom_b[0] = mix;
        atomicStore(&counters[0], mix);
    }
}

fn sync() {
    storageBarrier();
    workgroupBarrier();
}

fn mask_word(word: u32, w: u32) -> u32 {
    let base = w * 32u;
    if (base >= params.n_blocks) {
        return 0u;
    }
    let keep = params.n_blocks - base;
    if (keep >= 32u) {
        return word;
    }
    return word & ((1u << keep) - 1u);
}

@compute @workgroup_size(256)
fn dom_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    keep_bindings();
    let lane = lid.x;
    let words = params.words;
    for (var block = 0u; block < params.n_blocks; block++) {
        if (lane < words) {
            var word = 0u;
            if (block == 0u) {
                word = select(0u, 1u, lane == 0u);
            } else {
                word = 0xffffffffu;
                var preds = 0u;
                // Predecessors are earlier blocks. Scanning only those ids
                // keeps the read inside rows this dispatch has already written.
                for (var p = 0u; p < block; p++) {
                    let n = blocks[p * 4u + 3u];
                    let origin = blocks[p * 4u + 2u];
                    var hit = false;
                    for (var slot = 0u; slot < n; slot++) {
                        let at = origin + slot * 4u;
                        if (at < arrayLength(&blocks) && blocks[at] == block) {
                            hit = true;
                        }
                    }
                    if (hit) {
                        preds = preds + 1u;
                        word = word & dom_a[p * words + lane];
                    }
                }
                if (preds == 0u) {
                    word = 0u;
                }
                if (lane == (block >> 5u)) {
                    word = word | (1u << (block & 31u));
                }
            }
            dom_a[block * words + lane] = mask_word(word, lane);
        }
        sync();
    }
    if (lane == 0u) {
        atomicStore(&counters[6], 1u);
    }
}

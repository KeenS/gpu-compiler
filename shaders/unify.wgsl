// Bulk-synchronous union-find for first-order constructor equations.
// Parent pointers only ever decrease, and a node is linked at most once:
// the hook kernel CAS-es a root onto a smaller root and never writes a non-root.
// `counters` is [eq_count, dirty, error, err_a, err_b]. error 1 is a mismatch,
// error 2 means the equation buffer ran out of room.

const NO_DESC: u32 = 0xffffffffu;
const KIND_VAR: u32 = 0u;

struct Params {
    n_nodes: u32,
    n_eq: u32,
    eq_cap: u32,
    n_children: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> parent: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> desc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> emitted: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> nodes: array<u32>;
@group(0) @binding(5) var<storage, read> children: array<u32>;
@group(0) @binding(6) var<storage, read_write> eqs: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

fn node_kind(id: u32) -> u32 { return nodes[id * 4u]; }
fn node_extra(id: u32) -> u32 { return nodes[id * 4u + 1u]; }
fn node_child_start(id: u32) -> u32 { return nodes[id * 4u + 2u]; }
fn node_child_count(id: u32) -> u32 { return nodes[id * 4u + 3u]; }

// Every entry point mentions every binding so one pipeline layout fits all of them.
fn keep_bindings() {
    if (params.n_children == 0xffffffffu) {
        let mix = nodes[0] + children[0] + eqs[0];
        atomicStore(&parent[0], mix);
        atomicStore(&desc[0], mix);
        atomicStore(&emitted[0], mix);
        atomicStore(&counters[0], mix);
    }
}

fn find(start: u32) -> u32 {
    var i = start;
    let limit = params.n_nodes + 1u;
    for (var k = 0u; k < limit; k = k + 1u) {
        let p = atomicLoad(&parent[i]);
        if (p == i) {
            return i;
        }
        i = p;
    }
    return i;
}

@compute @workgroup_size(256)
fn compress_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    let start = gid.x;
    if (start >= params.n_nodes) {
        return;
    }
    let root = find(start);
    var x = start;
    let limit = params.n_nodes + 1u;
    for (var k = 0u; k < limit; k = k + 1u) {
        if (x == root) {
            return;
        }
        let p = atomicLoad(&parent[x]);
        atomicMin(&parent[x], root);
        if (p == x || p == root) {
            return;
        }
        x = p;
    }
}

@compute @workgroup_size(256)
fn hook_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    let e = gid.x;
    // The live equation count changes every round. The uniform holds capacity.
    let n_eq = atomicLoad(&counters[5]);
    if (e >= n_eq) {
        return;
    }
    var a = find(eqs[e * 2u]);
    var b = find(eqs[e * 2u + 1u]);
    if (a == b) {
        return;
    }
    if (a > b) {
        let tmp = a;
        a = b;
        b = tmp;
    }
    let previous = atomicCompareExchangeWeak(&parent[b], b, a).old_value;
    // Success links b onto a. Failure means another equation linked b first;
    // this equation has to be retried once the forest is compressed.
    if (previous == b) {
        atomicStore(&counters[1], 1u);
    } else {
        atomicStore(&counters[1], 1u);
    }
}

@compute @workgroup_size(256)
fn clear_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_nodes) {
        return;
    }
    atomicStore(&desc[i], NO_DESC);
}

@compute @workgroup_size(256)
fn install_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_nodes) {
        return;
    }
    if (node_kind(i) == KIND_VAR) {
        return;
    }
    let root = find(i);
    atomicMin(&desc[root], i);
}

@compute @workgroup_size(256)
fn decompose_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_nodes) {
        return;
    }
    if (node_kind(i) == KIND_VAR) {
        return;
    }
    let root = find(i);
    let winner = atomicLoad(&desc[root]);
    if (winner == NO_DESC || winner == i) {
        return;
    }
    let claimed = atomicCompareExchangeWeak(&emitted[i], 0u, 1u).old_value;
    if (claimed != 0u) {
        return;
    }
    let same = node_kind(winner) == node_kind(i)
        && node_extra(winner) == node_extra(i)
        && node_child_count(winner) == node_child_count(i);
    if (!same) {
        atomicStore(&counters[2], 1u);
        atomicStore(&counters[3], winner);
        atomicStore(&counters[4], i);
        return;
    }
    let wc = node_child_count(winner);
    let ws = node_child_start(winner);
    let isrc = node_child_start(i);
    for (var k = 0u; k < wc; k = k + 1u) {
        let slot = atomicAdd(&counters[0], 1u);
        if (slot >= params.eq_cap) {
            atomicStore(&counters[2], 2u);
            return;
        }
        eqs[slot * 2u] = children[ws + k];
        eqs[slot * 2u + 1u] = children[isrc + k];
    }
}

// Identity parent, empty descriptor, and a clear decompose-once flag.
@compute @workgroup_size(256)
fn reset_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let i = gid.x;
    if (i >= params.n_nodes) {
        return;
    }
    atomicStore(&parent[i], i);
    atomicStore(&desc[i], NO_DESC);
    atomicStore(&emitted[i], 0u);
}

// Snapshot the equation count and clear the dirty bit for this round.
@compute @workgroup_size(1)
fn begin_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (gid.x != 0u) {
        return;
    }
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    atomicStore(&counters[5], atomicLoad(&counters[0]));
    atomicStore(&counters[1], 0u);
}

// Count the round, then stop when nothing linked and nothing decomposed.
@compute @workgroup_size(1)
fn end_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (gid.x != 0u) {
        return;
    }
    if (atomicLoad(&counters[6]) == 1u) {
        return;
    }
    atomicAdd(&counters[7], 1u);
    if (atomicLoad(&counters[2]) != 0u) {
        atomicStore(&counters[6], 1u);
        return;
    }
    let dirty = atomicLoad(&counters[1]);
    let grew = atomicLoad(&counters[0]) != atomicLoad(&counters[5]);
    if (dirty == 0u && !grew) {
        atomicStore(&counters[6], 1u);
    }
}

@compute @workgroup_size(1)
fn finish_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (gid.x != 0u) {
        return;
    }
    if (atomicLoad(&counters[2]) == 0u && atomicLoad(&counters[6]) == 0u) {
        atomicStore(&counters[2], 4u);
    }
}

fn descriptor_of(root: u32) -> u32 {
    let d = atomicLoad(&desc[root]);
    if (d != NO_DESC) {
        return d;
    }
    if (node_kind(root) != KIND_VAR) {
        return root;
    }
    return NO_DESC;
}

// Parallel occurs check. Each thread walks one node's constructor spine.
// A cycle is a root that appears again through its own descriptor's children.
// Depth past 64 sets error 5 so the host can zonk that rare type.
@compute @workgroup_size(256)
fn occurs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (atomicLoad(&counters[2]) != 0u) {
        return;
    }
    let start = gid.x;
    if (start >= params.n_nodes) {
        return;
    }
    var stack_root: array<u32, 64>;
    var stack_k: array<u32, 64>;
    var sp = 1u;
    stack_root[0] = find(start);
    stack_k[0] = 0u;
    for (var steps = 0u; steps < 4096u; steps = steps + 1u) {
        if (sp == 0u) {
            return;
        }
        let top = sp - 1u;
        let root = stack_root[top];
        let desc_id = descriptor_of(root);
        if (desc_id == NO_DESC) {
            sp = top;
            continue;
        }
        let nchild = node_child_count(desc_id);
        let k = stack_k[top];
        if (k >= nchild) {
            sp = top;
            continue;
        }
        stack_k[top] = k + 1u;
        let child = children[node_child_start(desc_id) + k];
        let child_root = find(child);
        var cycle = false;
        for (var t = 0u; t <= top; t = t + 1u) {
            if (stack_root[t] == child_root) {
                cycle = true;
            }
        }
        if (cycle) {
            atomicStore(&counters[2], 3u);
            atomicStore(&counters[3], child_root);
            return;
        }
        if (sp >= 64u) {
            atomicStore(&counters[2], 5u);
            return;
        }
        stack_root[sp] = child_root;
        stack_k[sp] = 0u;
        sp = sp + 1u;
    }
    atomicStore(&counters[2], 5u);
}

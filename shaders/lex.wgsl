// Blocked lexer scan. `step` is a copy of `lexer::step` in src/lexer.rs.
// Mode is the low 4 bits, comment depth is the next 4. 256 states cover both.

const MODE_CODE: u32 = 0u;
const MODE_STR: u32 = 1u;
const MODE_SESC: u32 = 2u;
const MODE_COPEN: u32 = 3u;
const MODE_CBODY: u32 = 4u;
const MODE_CESC: u32 = 5u;
const MODE_CEND: u32 = 6u;
const MODE_COM: u32 = 7u;
const MODE_CLOSING: u32 = 8u;
const MODE_ERR: u32 = 9u;
const MODE_GAP: u32 = 10u;
const MAX_COMMENT_DEPTH: u32 = 15u;

struct Params {
    n_bytes: u32,
    n_chunks: u32,
    chunk_size: u32,
    offset: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bytes_in: array<u32>;
@group(0) @binding(2) var<storage, read> images_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> images_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> modes: array<u32>;

fn pack(mode: u32, depth: u32) -> u32 {
    return mode | (depth << 4u);
}

fn mode_of(state: u32) -> u32 {
    return state & 15u;
}

fn depth_of(state: u32) -> u32 {
    return state >> 4u;
}

fn is_ws(b: u32) -> bool {
    return b == 32u || b == 9u || b == 10u || b == 13u || b == 12u || b == 11u;
}

fn step(state: u32, byte: u32, next: u32) -> u32 {
    let mode = mode_of(state);
    let depth = depth_of(state);
    if (mode == MODE_ERR) {
        return state;
    }
    if (mode == MODE_CODE) {
        if (byte == 34u) {
            return pack(MODE_STR, 0u);
        }
        if (byte == 35u && next == 34u) {
            return pack(MODE_COPEN, 0u);
        }
        if (byte == 40u && next == 42u) {
            return pack(MODE_COM, 1u);
        }
        return pack(MODE_CODE, 0u);
    }
    if (mode == MODE_STR) {
        if (byte == 92u) {
            if (is_ws(next)) {
                return pack(MODE_GAP, 0u);
            }
            return pack(MODE_SESC, 0u);
        }
        if (byte == 34u) {
            return pack(MODE_CODE, 0u);
        }
        return pack(MODE_STR, 0u);
    }
    if (mode == MODE_SESC) {
        return pack(MODE_STR, 0u);
    }
    if (mode == MODE_GAP) {
        if (byte == 92u) {
            return pack(MODE_STR, 0u);
        }
        if (is_ws(byte)) {
            return pack(MODE_GAP, 0u);
        }
        return pack(MODE_ERR, 0u);
    }
    if (mode == MODE_COPEN) {
        if (byte == 34u) {
            return pack(MODE_CBODY, 0u);
        }
        return pack(MODE_ERR, 0u);
    }
    if (mode == MODE_CBODY) {
        if (byte == 92u) {
            return pack(MODE_CESC, 0u);
        }
        if (byte == 34u) {
            return pack(MODE_CODE, 0u);
        }
        return pack(MODE_CEND, 0u);
    }
    if (mode == MODE_CESC) {
        return pack(MODE_CEND, 0u);
    }
    if (mode == MODE_CEND) {
        if (byte == 34u) {
            return pack(MODE_CODE, 0u);
        }
        return pack(MODE_CEND, 0u);
    }
    if (mode == MODE_COM) {
        if (byte == 40u && next == 42u) {
            if (depth >= MAX_COMMENT_DEPTH) {
                return pack(MODE_ERR, 0u);
            }
            return pack(MODE_COM, depth + 1u);
        }
        if (byte == 42u && next == 41u) {
            return pack(MODE_CLOSING, depth);
        }
        return pack(MODE_COM, depth);
    }
    if (mode == MODE_CLOSING) {
        if (depth <= 1u) {
            return pack(MODE_CODE, 0u);
        }
        return pack(MODE_COM, depth - 1u);
    }
    return pack(MODE_ERR, 0u);
}

// Every entry point mentions every binding so one pipeline layout fits all three.
fn keep_bindings() {
    if (params.offset == 0xffffffffu && params.n_bytes == 0xffffffffu) {
        let mix = bytes_in[0] + images_in[0];
        images_out[0] = mix;
        modes[0] = mix;
    }
}

fn byte_at(i: u32) -> u32 {
    return bytes_in[i];
}

fn next_at(i: u32) -> u32 {
    if (i + 1u < params.n_bytes) {
        return bytes_in[i + 1u];
    }
    return 0u;
}

// One workgroup per chunk. Lane `s` is the start state.
@compute @workgroup_size(256, 1, 1)
fn image_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let s = gid.x;
    let chunk = gid.y;
    if (s >= 256u || chunk >= params.n_chunks) {
        return;
    }
    let start = chunk * params.chunk_size;
    var end = start + params.chunk_size;
    if (end > params.n_bytes) {
        end = params.n_bytes;
    }
    var state = s;
    var i = start;
    loop {
        if (i >= end) {
            break;
        }
        state = step(state, byte_at(i), next_at(i));
        i = i + 1u;
    }
    images_out[chunk * 256u + s] = state;
}

// Inclusive Hillis–Steele step. combine(left, right)[s] = right[left[s]].
@compute @workgroup_size(256, 1, 1)
fn scan_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let s = gid.x;
    let chunk = gid.y;
    if (s >= 256u || chunk >= params.n_chunks) {
        return;
    }
    if (chunk >= params.offset) {
        let mid = images_in[(chunk - params.offset) * 256u + s];
        images_out[chunk * 256u + s] = images_in[chunk * 256u + mid];
    } else {
        images_out[chunk * 256u + s] = images_in[chunk * 256u + s];
    }
}

// One thread per chunk. Writes the mode *before* each byte, plus the sentinel.
@compute @workgroup_size(256, 1, 1)
fn replay_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let chunk = gid.x;
    if (chunk >= params.n_chunks) {
        return;
    }
    var state = 0u;
    if (chunk > 0u) {
        state = images_in[(chunk - 1u) * 256u];
    }
    let start = chunk * params.chunk_size;
    var end = start + params.chunk_size;
    if (end > params.n_bytes) {
        end = params.n_bytes;
    }
    var i = start;
    loop {
        if (i >= end) {
            break;
        }
        modes[i] = state;
        state = step(state, byte_at(i), next_at(i));
        i = i + 1u;
    }
    if (end == params.n_bytes) {
        modes[params.n_bytes] = state;
    }
}

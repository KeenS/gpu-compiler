// Token packing. Modes come from the lexer scan. A byte starts a token under
// the same rule as `lexer::is_token_start`. An inclusive scan packs those
// starts, then one thread per byte writes a 6-word record:
// start, end, kind, lo, hi, err.
//
// Kinds: 1 ident, 2 number, 3 string, 4 char, 5 wild, 6 symbol.
// Keywords are 32 + index in `keyword_or_ident` order (32 abstype .. 68 withtype).
// Punctuation is 80 + index in `()[]{},;.`.
// Reserved symbols are 96 + index in `=`, `=>`, `->`, `|`, `:`, `#`.
// Numeric values and string escapes stay on the host. A non-zero counters[1]
// sends the host back to the sequential lexer so the message matches.

const MODE_CODE: u32 = 0u;
const MODE_ERR: u32 = 9u;
const NONE: u32 = 0xffffffffu;

struct Params {
    n_bytes: u32,
    offset: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bytes_in: array<u32>;
@group(0) @binding(2) var<storage, read> modes: array<u32>;
@group(0) @binding(3) var<storage, read_write> flags: array<u32>;
@group(0) @binding(4) var<storage, read> scan_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> scan_out: array<u32>;
@group(0) @binding(6) var<storage, read_write> tokens: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

fn keep_bindings() {
    if (params.n_bytes == 0xffffffffu && params.offset == 0xffffffffu) {
        let mix = bytes_in[0] + modes[0] + flags[0] + scan_in[0];
        scan_out[0] = mix;
        tokens[0] = mix;
        atomicStore(&counters[0], mix);
    }
}

fn byte_at(i: u32) -> u32 {
    return bytes_in[i];
}

fn mode_of(state: u32) -> u32 {
    return state & 15u;
}

fn is_ws(b: u32) -> bool {
    return b == 32u || b == 9u || b == 10u || b == 13u || b == 12u || b == 11u;
}

fn is_digit(b: u32) -> bool {
    return b >= 48u && b <= 57u;
}

fn is_ident_start(b: u32) -> bool {
    return (b >= 65u && b <= 90u) || (b >= 97u && b <= 122u) || b == 39u;
}

fn is_ident_cont(b: u32) -> bool {
    return is_ident_start(b) || is_digit(b) || b == 95u;
}

fn is_sym(b: u32) -> bool {
    return b == 33u || b == 37u || b == 38u || b == 36u || b == 35u
        || b == 43u || b == 45u || b == 47u || b == 58u || b == 60u
        || b == 61u || b == 62u || b == 63u || b == 64u || b == 92u
        || b == 126u || b == 96u || b == 94u || b == 124u || b == 42u;
}

fn is_num_char(b: u32) -> bool {
    return is_digit(b) || b == 126u || b == 46u || b == 101u || b == 69u;
}

// End index, or NONE when `start` is not a numeric literal.
fn number_end(start: u32) -> u32 {
    if (start >= params.n_bytes) {
        return NONE;
    }
    var j = start;
    if (byte_at(j) == 126u) {
        j = j + 1u;
    }
    if (j >= params.n_bytes || !is_digit(byte_at(j))) {
        return NONE;
    }
    loop {
        if (j >= params.n_bytes || !is_digit(byte_at(j))) {
            break;
        }
        j = j + 1u;
    }
    if (j + 1u < params.n_bytes && byte_at(j) == 46u && is_digit(byte_at(j + 1u))) {
        j = j + 1u;
        loop {
            if (j >= params.n_bytes || !is_digit(byte_at(j))) {
                break;
            }
            j = j + 1u;
        }
    }
    if (j < params.n_bytes && (byte_at(j) == 101u || byte_at(j) == 69u)) {
        var k = j + 1u;
        if (k < params.n_bytes && byte_at(k) == 126u) {
            k = k + 1u;
        }
        if (k < params.n_bytes && is_digit(byte_at(k))) {
            j = k + 1u;
            loop {
                if (j >= params.n_bytes || !is_digit(byte_at(j))) {
                    break;
                }
                j = j + 1u;
            }
        }
    }
    return j;
}

fn ident_continues(i: u32) -> bool {
    if (i == 0u) {
        return false;
    }
    let prev = byte_at(i - 1u);
    let cur = byte_at(i);
    if (!is_ident_cont(cur) || !(is_ident_start(prev) || is_ident_cont(prev))) {
        return false;
    }
    var k = i;
    loop {
        if (k == 0u) {
            break;
        }
        let p = byte_at(k - 1u);
        if (!(is_ident_start(p) || is_ident_cont(p))) {
            break;
        }
        k = k - 1u;
    }
    return is_ident_start(byte_at(k));
}

fn number_continues(i: u32) -> bool {
    if (i == 0u) {
        return false;
    }
    var k = i;
    let limit = select(0u, i - 128u, i >= 128u);
    loop {
        if (k <= limit) {
            break;
        }
        if (!is_num_char(byte_at(k - 1u))) {
            break;
        }
        k = k - 1u;
    }
    var s = i;
    loop {
        if (s <= k) {
            break;
        }
        s = s - 1u;
        if (byte_at(s) == 126u && s > 0u && is_sym(byte_at(s - 1u))) {
            continue;
        }
        let end = number_end(s);
        if (end != NONE && end > i) {
            return true;
        }
    }
    return false;
}

fn continues_token(i: u32) -> bool {
    if (i == 0u || mode_of(modes[i]) != MODE_CODE || mode_of(modes[i - 1u]) != MODE_CODE) {
        return false;
    }
    let prev = byte_at(i - 1u);
    let cur = byte_at(i);
    if (is_ws(prev) || is_ws(cur)) {
        return false;
    }
    if (prev == 40u && cur == 42u) {
        return false;
    }
    return ident_continues(i) || number_continues(i) || (is_sym(prev) && is_sym(cur));
}

fn token_start(i: u32) -> bool {
    if (i >= params.n_bytes) {
        return false;
    }
    if (mode_of(modes[i]) != MODE_CODE || is_ws(byte_at(i))) {
        return false;
    }
    let b = byte_at(i);
    if (b == 40u && i + 1u < params.n_bytes && byte_at(i + 1u) == 42u) {
        return false;
    }
    return i == 0u || !continues_token(i);
}

fn ident_end(start: u32) -> u32 {
    var j = start + 1u;
    loop {
        if (j >= params.n_bytes) {
            break;
        }
        if (mode_of(modes[j]) != MODE_CODE || !is_ident_cont(byte_at(j))) {
            break;
        }
        j = j + 1u;
    }
    return j;
}

fn symbol_end(start: u32) -> u32 {
    var j = start + 1u;
    loop {
        if (j >= params.n_bytes) {
            break;
        }
        if (mode_of(modes[j]) != MODE_CODE || !is_sym(byte_at(j))) {
            break;
        }
        j = j + 1u;
    }
    return j;
}

fn delimited_end(start: u32) -> u32 {
    var j = start + 1u;
    loop {
        if (j > params.n_bytes) {
            return NONE;
        }
        let mode = mode_of(modes[j]);
        if (mode == MODE_CODE) {
            return j;
        }
        if (mode == MODE_ERR) {
            return NONE;
        }
        j = j + 1u;
    }
    return NONE;
}

fn keyword_kind(start: u32, end: u32) -> u32 {
    let n = end - start;
    if (n == 7u && byte_at(start + 0u) == 97u && byte_at(start + 1u) == 98u && byte_at(start + 2u) == 115u && byte_at(start + 3u) == 116u && byte_at(start + 4u) == 121u && byte_at(start + 5u) == 112u && byte_at(start + 6u) == 101u) { return 32u; }
    if (n == 3u && byte_at(start + 0u) == 97u && byte_at(start + 1u) == 110u && byte_at(start + 2u) == 100u) { return 33u; }
    if (n == 7u && byte_at(start + 0u) == 97u && byte_at(start + 1u) == 110u && byte_at(start + 2u) == 100u && byte_at(start + 3u) == 97u && byte_at(start + 4u) == 108u && byte_at(start + 5u) == 115u && byte_at(start + 6u) == 111u) { return 34u; }
    if (n == 2u && byte_at(start + 0u) == 97u && byte_at(start + 1u) == 115u) { return 35u; }
    if (n == 4u && byte_at(start + 0u) == 99u && byte_at(start + 1u) == 97u && byte_at(start + 2u) == 115u && byte_at(start + 3u) == 101u) { return 36u; }
    if (n == 8u && byte_at(start + 0u) == 100u && byte_at(start + 1u) == 97u && byte_at(start + 2u) == 116u && byte_at(start + 3u) == 97u && byte_at(start + 4u) == 116u && byte_at(start + 5u) == 121u && byte_at(start + 6u) == 112u && byte_at(start + 7u) == 101u) { return 37u; }
    if (n == 2u && byte_at(start + 0u) == 100u && byte_at(start + 1u) == 111u) { return 38u; }
    if (n == 4u && byte_at(start + 0u) == 101u && byte_at(start + 1u) == 108u && byte_at(start + 2u) == 115u && byte_at(start + 3u) == 101u) { return 39u; }
    if (n == 3u && byte_at(start + 0u) == 101u && byte_at(start + 1u) == 110u && byte_at(start + 2u) == 100u) { return 40u; }
    if (n == 9u && byte_at(start + 0u) == 101u && byte_at(start + 1u) == 120u && byte_at(start + 2u) == 99u && byte_at(start + 3u) == 101u && byte_at(start + 4u) == 112u && byte_at(start + 5u) == 116u && byte_at(start + 6u) == 105u && byte_at(start + 7u) == 111u && byte_at(start + 8u) == 110u) { return 41u; }
    if (n == 2u && byte_at(start + 0u) == 102u && byte_at(start + 1u) == 110u) { return 42u; }
    if (n == 3u && byte_at(start + 0u) == 102u && byte_at(start + 1u) == 117u && byte_at(start + 2u) == 110u) { return 43u; }
    if (n == 6u && byte_at(start + 0u) == 104u && byte_at(start + 1u) == 97u && byte_at(start + 2u) == 110u && byte_at(start + 3u) == 100u && byte_at(start + 4u) == 108u && byte_at(start + 5u) == 101u) { return 44u; }
    if (n == 2u && byte_at(start + 0u) == 105u && byte_at(start + 1u) == 102u) { return 45u; }
    if (n == 2u && byte_at(start + 0u) == 105u && byte_at(start + 1u) == 110u) { return 46u; }
    if (n == 5u && byte_at(start + 0u) == 105u && byte_at(start + 1u) == 110u && byte_at(start + 2u) == 102u && byte_at(start + 3u) == 105u && byte_at(start + 4u) == 120u) { return 47u; }
    if (n == 6u && byte_at(start + 0u) == 105u && byte_at(start + 1u) == 110u && byte_at(start + 2u) == 102u && byte_at(start + 3u) == 105u && byte_at(start + 4u) == 120u && byte_at(start + 5u) == 114u) { return 48u; }
    if (n == 3u && byte_at(start + 0u) == 108u && byte_at(start + 1u) == 101u && byte_at(start + 2u) == 116u) { return 49u; }
    if (n == 5u && byte_at(start + 0u) == 108u && byte_at(start + 1u) == 111u && byte_at(start + 2u) == 99u && byte_at(start + 3u) == 97u && byte_at(start + 4u) == 108u) { return 50u; }
    if (n == 6u && byte_at(start + 0u) == 110u && byte_at(start + 1u) == 111u && byte_at(start + 2u) == 110u && byte_at(start + 3u) == 102u && byte_at(start + 4u) == 105u && byte_at(start + 5u) == 120u) { return 51u; }
    if (n == 2u && byte_at(start + 0u) == 111u && byte_at(start + 1u) == 102u) { return 52u; }
    if (n == 2u && byte_at(start + 0u) == 111u && byte_at(start + 1u) == 112u) { return 53u; }
    if (n == 4u && byte_at(start + 0u) == 111u && byte_at(start + 1u) == 112u && byte_at(start + 2u) == 101u && byte_at(start + 3u) == 110u) { return 54u; }
    if (n == 6u && byte_at(start + 0u) == 111u && byte_at(start + 1u) == 114u && byte_at(start + 2u) == 101u && byte_at(start + 3u) == 108u && byte_at(start + 4u) == 115u && byte_at(start + 5u) == 101u) { return 55u; }
    if (n == 5u && byte_at(start + 0u) == 114u && byte_at(start + 1u) == 97u && byte_at(start + 2u) == 105u && byte_at(start + 3u) == 115u && byte_at(start + 4u) == 101u) { return 56u; }
    if (n == 3u && byte_at(start + 0u) == 114u && byte_at(start + 1u) == 101u && byte_at(start + 2u) == 99u) { return 57u; }
    if (n == 7u && byte_at(start + 0u) == 115u && byte_at(start + 1u) == 104u && byte_at(start + 2u) == 97u && byte_at(start + 3u) == 114u && byte_at(start + 4u) == 105u && byte_at(start + 5u) == 110u && byte_at(start + 6u) == 103u) { return 58u; }
    if (n == 3u && byte_at(start + 0u) == 115u && byte_at(start + 1u) == 105u && byte_at(start + 2u) == 103u) { return 59u; }
    if (n == 9u && byte_at(start + 0u) == 115u && byte_at(start + 1u) == 105u && byte_at(start + 2u) == 103u && byte_at(start + 3u) == 110u && byte_at(start + 4u) == 97u && byte_at(start + 5u) == 116u && byte_at(start + 6u) == 117u && byte_at(start + 7u) == 114u && byte_at(start + 8u) == 101u) { return 60u; }
    if (n == 6u && byte_at(start + 0u) == 115u && byte_at(start + 1u) == 116u && byte_at(start + 2u) == 114u && byte_at(start + 3u) == 117u && byte_at(start + 4u) == 99u && byte_at(start + 5u) == 116u) { return 61u; }
    if (n == 9u && byte_at(start + 0u) == 115u && byte_at(start + 1u) == 116u && byte_at(start + 2u) == 114u && byte_at(start + 3u) == 117u && byte_at(start + 4u) == 99u && byte_at(start + 5u) == 116u && byte_at(start + 6u) == 117u && byte_at(start + 7u) == 114u && byte_at(start + 8u) == 101u) { return 62u; }
    if (n == 4u && byte_at(start + 0u) == 116u && byte_at(start + 1u) == 104u && byte_at(start + 2u) == 101u && byte_at(start + 3u) == 110u) { return 63u; }
    if (n == 4u && byte_at(start + 0u) == 116u && byte_at(start + 1u) == 121u && byte_at(start + 2u) == 112u && byte_at(start + 3u) == 101u) { return 64u; }
    if (n == 3u && byte_at(start + 0u) == 118u && byte_at(start + 1u) == 97u && byte_at(start + 2u) == 108u) { return 65u; }
    if (n == 5u && byte_at(start + 0u) == 119u && byte_at(start + 1u) == 104u && byte_at(start + 2u) == 105u && byte_at(start + 3u) == 108u && byte_at(start + 4u) == 101u) { return 66u; }
    if (n == 4u && byte_at(start + 0u) == 119u && byte_at(start + 1u) == 105u && byte_at(start + 2u) == 116u && byte_at(start + 3u) == 104u) { return 67u; }
    if (n == 8u && byte_at(start + 0u) == 119u && byte_at(start + 1u) == 105u && byte_at(start + 2u) == 116u && byte_at(start + 3u) == 104u && byte_at(start + 4u) == 116u && byte_at(start + 5u) == 121u && byte_at(start + 6u) == 112u && byte_at(start + 7u) == 101u) { return 68u; }
    return 1u;
}

fn symbol_kind(start: u32, end: u32) -> u32 {
    let n = end - start;
    if (n == 1u) {
        let b = byte_at(start);
        if (b == 61u) { return 96u; }
        if (b == 124u) { return 99u; }
        if (b == 58u) { return 100u; }
        if (b == 35u) { return 101u; }
    }
    if (n == 2u) {
        let a = byte_at(start);
        let b = byte_at(start + 1u);
        if (a == 61u && b == 62u) { return 97u; }
        if (a == 45u && b == 62u) { return 98u; }
    }
    return 6u;
}

fn punct_kind(b: u32) -> u32 {
    if (b == 40u) { return 80u; }
    if (b == 41u) { return 81u; }
    if (b == 91u) { return 82u; }
    if (b == 93u) { return 83u; }
    if (b == 123u) { return 84u; }
    if (b == 125u) { return 85u; }
    if (b == 44u) { return 86u; }
    if (b == 59u) { return 87u; }
    if (b == 46u) { return 88u; }
    return 0u;
}

fn flag_error() {
    atomicStore(&counters[1], 1u);
}

fn write_tok(pos: u32, start: u32, end: u32, kind: u32) {
    let base = pos * 6u;
    tokens[base] = start;
    tokens[base + 1u] = end;
    tokens[base + 2u] = kind;
    tokens[base + 3u] = 0u;
    tokens[base + 4u] = 0u;
    tokens[base + 5u] = 0u;
}

@compute @workgroup_size(256)
fn mark_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let i = gid.x;
    if (i >= params.n_bytes) {
        return;
    }
    if (mode_of(modes[i]) == MODE_ERR) {
        flag_error();
    }
    let bit = select(0u, 1u, token_start(i));
    flags[i] = bit;
    scan_out[i] = bit;
}

@compute @workgroup_size(256)
fn scan_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let i = gid.x;
    if (i >= params.n_bytes) {
        return;
    }
    var value = scan_in[i];
    if (i >= params.offset) {
        value = value + scan_in[i - params.offset];
    }
    scan_out[i] = value;
}

@compute @workgroup_size(256)
fn emit_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    let i = gid.x;
    if (i >= params.n_bytes || flags[i] == 0u) {
        return;
    }
    let pos = scan_in[i] - 1u;
    let b = byte_at(i);
    if (b == 34u) {
        let end = delimited_end(i);
        if (end == NONE) {
            flag_error();
            write_tok(pos, i, i + 1u, 3u);
            return;
        }
        write_tok(pos, i, end, 3u);
        return;
    }
    if (b == 35u && i + 1u < params.n_bytes && byte_at(i + 1u) == 34u) {
        let end = delimited_end(i);
        if (end == NONE) {
            flag_error();
            write_tok(pos, i, i + 1u, 4u);
            return;
        }
        write_tok(pos, i, end, 4u);
        return;
    }
    if (is_digit(b) || (b == 126u && i + 1u < params.n_bytes && is_digit(byte_at(i + 1u)))) {
        let end = number_end(i);
        if (end == NONE) {
            flag_error();
            write_tok(pos, i, i + 1u, 2u);
            return;
        }
        write_tok(pos, i, end, 2u);
        return;
    }
    if (b == 95u) {
        if (i + 1u < params.n_bytes && is_ident_cont(byte_at(i + 1u))) {
            flag_error();
        }
        write_tok(pos, i, i + 1u, 5u);
        return;
    }
    if (is_ident_start(b)) {
        let end = ident_end(i);
        write_tok(pos, i, end, keyword_kind(i, end));
        return;
    }
    if (is_sym(b)) {
        let end = symbol_end(i);
        write_tok(pos, i, end, symbol_kind(i, end));
        return;
    }
    let kind = punct_kind(b);
    if (kind == 0u) {
        flag_error();
        write_tok(pos, i, i + 1u, 0u);
        return;
    }
    write_tok(pos, i, i + 1u, kind);
}

@compute @workgroup_size(1)
fn count_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    keep_bindings();
    if (gid.x != 0u) {
        return;
    }
    if (params.n_bytes == 0u) {
        atomicStore(&counters[0], 0u);
    } else {
        atomicStore(&counters[0], scan_in[params.n_bytes - 1u]);
    }
    if (mode_of(modes[params.n_bytes]) != MODE_CODE) {
        flag_error();
    }
}

//! Lexer built around a finite-state scan.
//!
//! Nested comments make Standard ML's lexer state unbounded, so the state is
//! packed as `(mode, depth)` with a fixed depth cap. `step` is a pure
//! transition. Running it left to right produces one mode per byte; the same
//! transition runs as a blocked parallel scan on the GPU. Token boundaries
//! are then read off that mode array, so the CPU and the GPU share one
//! tokenizer.

use crate::error::{Error, Result, Span};
use crate::token::{Token, TokenKind};

pub const MODE_CODE: u32 = 0;
pub const MODE_STR: u32 = 1;
pub const MODE_SESC: u32 = 2;
pub const MODE_COPEN: u32 = 3;
pub const MODE_CBODY: u32 = 4;
pub const MODE_CESC: u32 = 5;
pub const MODE_CEND: u32 = 6;
pub const MODE_COM: u32 = 7;
pub const MODE_CLOSING: u32 = 8;
pub const MODE_ERR: u32 = 9;
/// Formatting gap inside a string: `\` whitespace `\`.
pub const MODE_GAP: u32 = 10;

const MODE_BITS: u32 = 4;
const MODE_MASK: u32 = 0b1111;
pub const MAX_COMMENT_DEPTH: u32 = 15;

pub fn pack(mode: u32, depth: u32) -> u32 {
    mode | (depth << MODE_BITS)
}

pub fn mode_of(state: u32) -> u32 {
    state & MODE_MASK
}

pub fn depth_of(state: u32) -> u32 {
    state >> MODE_BITS
}

pub fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | 0x0b)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'\''
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'\''
}

pub fn is_sym(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'%'
            | b'&'
            | b'$'
            | b'#'
            | b'+'
            | b'-'
            | b'/'
            | b':'
            | b'<'
            | b'='
            | b'>'
            | b'?'
            | b'@'
            | b'\\'
            | b'~'
            | b'`'
            | b'^'
            | b'|'
            | b'*'
    )
}

/// One byte of the lexer automaton. `next` is the following byte, or 0 at EOF.
///
/// `state` is the mode *before* consuming `byte`. The result is the mode of the
/// next byte. This function is duplicated in `shaders/lex.wgsl`; keep them in lockstep.
pub fn step(state: u32, byte: u8, next: u8) -> u32 {
    let mode = mode_of(state);
    let depth = depth_of(state);
    if mode == MODE_ERR {
        return state;
    }
    match mode {
        MODE_CODE => {
            if byte == b'"' {
                pack(MODE_STR, 0)
            } else if byte == b'#' && next == b'"' {
                pack(MODE_COPEN, 0)
            } else if byte == b'(' && next == b'*' {
                pack(MODE_COM, 1)
            } else {
                pack(MODE_CODE, 0)
            }
        }
        MODE_STR => {
            if byte == b'\\' {
                if is_ws(next) {
                    pack(MODE_GAP, 0)
                } else {
                    pack(MODE_SESC, 0)
                }
            } else if byte == b'"' {
                pack(MODE_CODE, 0)
            } else {
                pack(MODE_STR, 0)
            }
        }
        MODE_SESC => pack(MODE_STR, 0),
        MODE_GAP => {
            if byte == b'\\' {
                pack(MODE_STR, 0)
            } else if is_ws(byte) {
                pack(MODE_GAP, 0)
            } else {
                pack(MODE_ERR, 0)
            }
        }
        MODE_COPEN => {
            if byte == b'"' {
                pack(MODE_CBODY, 0)
            } else {
                pack(MODE_ERR, 0)
            }
        }
        MODE_CBODY => {
            if byte == b'\\' {
                pack(MODE_CESC, 0)
            } else if byte == b'"' {
                pack(MODE_CODE, 0)
            } else {
                pack(MODE_CEND, 0)
            }
        }
        MODE_CESC => pack(MODE_CEND, 0),
        MODE_CEND => {
            if byte == b'"' {
                pack(MODE_CODE, 0)
            } else {
                pack(MODE_CEND, 0)
            }
        }
        MODE_COM => {
            if byte == b'(' && next == b'*' {
                if depth >= MAX_COMMENT_DEPTH {
                    pack(MODE_ERR, 0)
                } else {
                    pack(MODE_COM, depth + 1)
                }
            } else if byte == b'*' && next == b')' {
                pack(MODE_CLOSING, depth)
            } else {
                pack(MODE_COM, depth)
            }
        }
        MODE_CLOSING => {
            if depth <= 1 {
                pack(MODE_CODE, 0)
            } else {
                pack(MODE_COM, depth - 1)
            }
        }
        _ => pack(MODE_ERR, 0),
    }
}

/// Mode before each byte, plus a sentinel at `src.len()`.
pub fn cpu_modes(src: &str) -> Vec<u32> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut modes = vec![0u32; n + 1];
    let mut state = pack(MODE_CODE, 0);
    modes[0] = state;
    for i in 0..n {
        let next = if i + 1 < n { bytes[i + 1] } else { 0 };
        state = step(state, bytes[i], next);
        modes[i + 1] = state;
    }
    modes
}

pub fn tokenize(src: &str, modes: &[u32]) -> Result<Vec<Token>> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    if modes.len() != n + 1 {
        return Err(Error::new(
            Span::EMPTY,
            "internal error: lexer mode vector has the wrong length",
        ));
    }
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < n {
        let mode = mode_of(modes[i]);
        if mode == MODE_ERR {
            return Err(Error::new(
                Span::new(i, i + 1),
                lexer_mode_message(mode, modes[n]),
            ));
        }
        if mode != MODE_CODE {
            i += 1;
            continue;
        }
        let b = bytes[i];
        if is_ws(b) {
            i += 1;
            continue;
        }
        if b == b'(' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 1;
            continue;
        }
        if b == b'"' {
            let end = delimited_end(src, modes, i)?;
            let text = decode_string(src, i, end)?;
            tokens.push(Token {
                kind: TokenKind::String(text),
                span: Span::new(i, end),
            });
            i = end;
            continue;
        }
        if b == b'#' && i + 1 < n && bytes[i + 1] == b'"' {
            let end = delimited_end(src, modes, i)?;
            let ch = decode_char(src, i, end)?;
            tokens.push(Token {
                kind: TokenKind::Char(ch),
                span: Span::new(i, end),
            });
            i = end;
            continue;
        }
        if b.is_ascii_digit() || (b == b'~' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let (end, kind) = scan_number(src, i)?;
            tokens.push(Token {
                kind,
                span: Span::new(i, end),
            });
            i = end;
            continue;
        }
        if b == b'_' {
            if i + 1 < n && is_ident_cont(bytes[i + 1]) && bytes[i + 1] != b'_' {
                return Err(Error::new(
                    Span::new(i, i + 1),
                    "an identifier cannot start with '_'",
                ));
            }
            // A run of underscores is a wildcard only when it is a single `_`.
            if i + 1 < n && bytes[i + 1] == b'_' {
                return Err(Error::new(
                    Span::new(i, i + 1),
                    "an identifier cannot start with '_'",
                ));
            }
            tokens.push(Token {
                kind: TokenKind::Wild,
                span: Span::new(i, i + 1),
            });
            i += 1;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < n && mode_of(modes[j]) == MODE_CODE && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let text = &src[i..j];
            tokens.push(Token {
                kind: keyword_or_ident(text),
                span: Span::new(i, j),
            });
            i = j;
            continue;
        }
        if is_sym(b) {
            let mut j = i + 1;
            while j < n && mode_of(modes[j]) == MODE_CODE && is_sym(bytes[j]) {
                j += 1;
            }
            let text = &src[i..j];
            tokens.push(Token {
                kind: reserved_symbol(text),
                span: Span::new(i, j),
            });
            i = j;
            continue;
        }
        let kind = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'[' => TokenKind::LBrack,
            b']' => TokenKind::RBrack,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b'.' => TokenKind::Dot,
            _ => {
                return Err(Error::new(
                    Span::new(i, i + 1),
                    format!("unexpected character U+{:04X}", b as u32),
                ));
            }
        };
        tokens.push(Token {
            kind,
            span: Span::new(i, i + 1),
        });
        i += 1;
    }
    match mode_of(modes[n]) {
        MODE_CODE => {}
        mode => {
            return Err(Error::new(
                Span::new(n.saturating_sub(1), n),
                lexer_mode_message(mode, modes[n]),
            ));
        }
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(n, n),
    });
    Ok(tokens)
}

fn lexer_mode_message(mode: u32, final_state: u32) -> String {
    match mode_of(final_state).max(mode) {
        MODE_COM | MODE_CLOSING => "unterminated comment".into(),
        MODE_STR | MODE_SESC | MODE_GAP => "unterminated string".into(),
        MODE_COPEN | MODE_CBODY | MODE_CESC | MODE_CEND => "unterminated character literal".into(),
        MODE_ERR => "lexical error (comment nested too deeply, or a bad string gap)".into(),
        _ => "lexical error".into(),
    }
}

fn delimited_end(src: &str, modes: &[u32], start: usize) -> Result<usize> {
    let n = src.len();
    let mut j = start + 1;
    while j <= n {
        match mode_of(modes[j]) {
            MODE_CODE => return Ok(j),
            MODE_ERR => {
                return Err(Error::new(
                    Span::new(start, j.min(n)),
                    lexer_mode_message(MODE_ERR, modes[j]),
                ));
            }
            _ => j += 1,
        }
    }
    Err(Error::new(
        Span::new(start, n),
        if src.as_bytes()[start] == b'"' {
            "unterminated string"
        } else {
            "unterminated character literal"
        },
    ))
}

fn keyword_or_ident(text: &str) -> TokenKind {
    match text {
        "abstype" => TokenKind::Abstype,
        "and" => TokenKind::And,
        "andalso" => TokenKind::Andalso,
        "as" => TokenKind::As,
        "case" => TokenKind::Case,
        "datatype" => TokenKind::Datatype,
        "do" => TokenKind::Do,
        "else" => TokenKind::Else,
        "end" => TokenKind::End,
        "exception" => TokenKind::Exception,
        "fn" => TokenKind::Fn,
        "fun" => TokenKind::Fun,
        "handle" => TokenKind::Handle,
        "if" => TokenKind::If,
        "in" => TokenKind::In,
        "infix" => TokenKind::Infix,
        "infixr" => TokenKind::Infixr,
        "let" => TokenKind::Let,
        "local" => TokenKind::Local,
        "nonfix" => TokenKind::Nonfix,
        "of" => TokenKind::Of,
        "op" => TokenKind::Op,
        "open" => TokenKind::Open,
        "orelse" => TokenKind::Orelse,
        "raise" => TokenKind::Raise,
        "rec" => TokenKind::Rec,
        "sharing" => TokenKind::Sharing,
        "sig" => TokenKind::Sig,
        "signature" => TokenKind::Signature,
        "struct" => TokenKind::Struct,
        "structure" => TokenKind::Structure,
        "then" => TokenKind::Then,
        "type" => TokenKind::Type,
        "val" => TokenKind::Val,
        "while" => TokenKind::While,
        "with" => TokenKind::With,
        "withtype" => TokenKind::Withtype,
        _ => TokenKind::Ident(text.to_string()),
    }
}

fn reserved_symbol(text: &str) -> TokenKind {
    match text {
        "=" => TokenKind::Equals,
        "=>" => TokenKind::DArrow,
        "->" => TokenKind::Arrow,
        "|" => TokenKind::Bar,
        ":" => TokenKind::Colon,
        "#" => TokenKind::Hash,
        _ => TokenKind::Sym(text.to_string()),
    }
}

fn scan_number(src: &str, start: usize) -> Result<(usize, TokenKind)> {
    let bytes = src.as_bytes();
    let Some(j) = number_end(bytes, start) else {
        return Err(Error::new(Span::new(start, start), "expected a number"));
    };
    let mut is_real = false;
    let body = &bytes[start..j];
    if body.contains(&b'.') || body.contains(&b'e') || body.contains(&b'E') {
        is_real = true;
    }
    let spelling = src[start..j].replace('~', "-");
    if is_real {
        let value: f64 = spelling.parse().map_err(|_| {
            Error::new(
                Span::new(start, j),
                format!("invalid real literal '{spelling}'"),
            )
        })?;
        Ok((j, TokenKind::Real(value)))
    } else {
        let value: i64 = spelling.parse().map_err(|_| {
            Error::new(
                Span::new(start, j),
                format!("integer literal '{spelling}' does not fit in 64 bits"),
            )
        })?;
        Ok((j, TokenKind::Int(value)))
    }
}

fn decode_string(src: &str, start: usize, end: usize) -> Result<String> {
    decode_string_contents(src, start + 1, end - 1, Span::new(start, end))
}

fn decode_char(src: &str, start: usize, end: usize) -> Result<char> {
    // #" ... "
    let span = Span::new(start, end);
    let bytes = src.as_bytes();
    // skip #"
    if end < start + 3 || bytes[start] != b'#' || bytes[start + 1] != b'"' || bytes[end - 1] != b'"'
    {
        return Err(Error::new(span, "invalid character literal"));
    }
    let text = decode_string_contents(src, start + 2, end - 1, span)?;
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(Error::new(
            span,
            "a character literal must contain exactly one character",
        )),
    }
}

fn decode_string_contents(src: &str, mut i: usize, end: usize, span: Span) -> Result<String> {
    let bytes = src.as_bytes();
    let mut out = String::new();
    while i < end {
        if bytes[i] != b'\\' {
            let ch = src[i..]
                .chars()
                .next()
                .ok_or_else(|| Error::new(span, "invalid UTF-8 in string"))?;
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i >= end {
            return Err(Error::new(span, "unterminated escape in string"));
        }
        let e = bytes[i];
        if is_ws(e) {
            while i < end && is_ws(bytes[i]) {
                i += 1;
            }
            if i >= end || bytes[i] != b'\\' {
                return Err(Error::new(
                    span,
                    "a string formatting gap must end with '\\'",
                ));
            }
            i += 1;
            continue;
        }
        match e {
            b'a' => out.push('\u{0007}'),
            b'b' => out.push('\u{0008}'),
            b't' => out.push('\t'),
            b'n' => out.push('\n'),
            b'v' => out.push('\u{000B}'),
            b'f' => out.push('\u{000C}'),
            b'r' => out.push('\r'),
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'^' => {
                i += 1;
                if i >= end {
                    return Err(Error::new(span, "unterminated control escape"));
                }
                let c = bytes[i];
                if !(64..=95).contains(&c) {
                    return Err(Error::new(span, "invalid control escape"));
                }
                out.push(char::from(c - 64));
            }
            d if d.is_ascii_digit() => {
                if i + 2 >= end || !bytes[i + 1].is_ascii_digit() || !bytes[i + 2].is_ascii_digit()
                {
                    return Err(Error::new(
                        span,
                        "a numeric escape needs three decimal digits",
                    ));
                }
                let n = (bytes[i] - b'0') as u32 * 100
                    + (bytes[i + 1] - b'0') as u32 * 10
                    + (bytes[i + 2] - b'0') as u32;
                let Some(ch) = char::from_u32(n) else {
                    return Err(Error::new(span, format!("invalid numeric escape \\{n}")));
                };
                out.push(ch);
                i += 3;
                continue;
            }
            _ => {
                return Err(Error::new(
                    span,
                    format!("unknown string escape '\\{}'", e as char),
                ));
            }
        }
        i += 1;
    }
    Ok(out)
}

/// Byte `i` begins a token. Comment and string interiors are not `MODE_CODE`,
/// so what remains is maximal munch over code bytes. `continues_token` is the
/// adjacent rule; the GPU marker in `shaders/tok.wgsl` is the same rule.
pub fn is_token_start(src: &str, modes: &[u32], i: usize) -> bool {
    let bytes = src.as_bytes();
    if i >= bytes.len() || modes.len() != bytes.len() + 1 {
        return false;
    }
    if mode_of(modes[i]) != MODE_CODE || is_ws(bytes[i]) {
        return false;
    }
    if bytes[i] == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
        return false;
    }
    i == 0 || !continues_token(bytes, modes, i)
}

fn continues_token(bytes: &[u8], modes: &[u32], i: usize) -> bool {
    if i == 0 || mode_of(modes[i]) != MODE_CODE || mode_of(modes[i - 1]) != MODE_CODE {
        return false;
    }
    let prev = bytes[i - 1];
    let cur = bytes[i];
    if is_ws(prev) || is_ws(cur) {
        return false;
    }
    if prev == b'(' && cur == b'*' {
        return false;
    }
    ident_continues(bytes, i) || number_continues(bytes, i) || (is_sym(prev) && is_sym(cur))
}

fn ident_continues(bytes: &[u8], i: usize) -> bool {
    let prev = bytes[i - 1];
    let cur = bytes[i];
    if !is_ident_cont(cur) || !(is_ident_start(prev) || is_ident_cont(prev)) {
        return false;
    }
    // The run must begin with a letter or `'`. A digit starts a number (`1e`),
    // and `_` is a wildcard, so neither carries the following characters.
    let mut k = i;
    while k > 0 && (is_ident_start(bytes[k - 1]) || is_ident_cont(bytes[k - 1])) {
        k -= 1;
    }
    is_ident_start(bytes[k])
}

fn is_num_char(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'~' | b'.' | b'e' | b'E')
}

fn number_continues(bytes: &[u8], i: usize) -> bool {
    let mut k = i;
    let limit = i.saturating_sub(128);
    while k > limit && is_num_char(bytes[k - 1]) {
        k -= 1;
    }
    let mut s = i;
    while s > k {
        s -= 1;
        if bytes[s] == b'~' && s > 0 && is_sym(bytes[s - 1]) {
            continue;
        }
        if let Some(end) = number_end(bytes, s) {
            if end > i {
                return true;
            }
        }
    }
    false
}

/// End index of a numeric literal starting at `start`, if one starts there.
pub fn number_end(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start >= n {
        return None;
    }
    let mut j = start;
    if bytes[j] == b'~' {
        j += 1;
    }
    if j >= n || !bytes[j].is_ascii_digit() {
        return None;
    }
    while j < n && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j + 1 < n && bytes[j] == b'.' && bytes[j + 1].is_ascii_digit() {
        j += 1;
        while j < n && bytes[j].is_ascii_digit() {
            j += 1;
        }
    }
    if j < n && (bytes[j] == b'e' || bytes[j] == b'E') {
        let mut k = j + 1;
        if k < n && bytes[k] == b'~' {
            k += 1;
        }
        if k < n && bytes[k].is_ascii_digit() {
            j = k + 1;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
        }
    }
    Some(j)
}

/// Lex `src` with modes computed on the CPU.
pub fn lex_cpu(src: &str) -> Result<Vec<Token>> {
    let modes = cpu_modes(src);
    tokenize(src, &modes)
}

/// Turn GPU token records into tokens. Each record is
/// `start, end, kind, lo, hi, err`. Kinds match `shaders/tok.wgsl`.
/// The host parses numbers and decodes strings so the messages stay here.
pub fn assemble_gpu_tokens(src: &str, words: &[u32]) -> Result<Vec<Token>> {
    if words.len() % 6 != 0 {
        return Err(Error::new(
            Span::EMPTY,
            "internal error: gpu token record has a bad width",
        ));
    }
    let mut tokens = Vec::with_capacity(words.len() / 6 + 1);
    for rec in words.chunks(6) {
        let start = rec[0] as usize;
        let end = rec[1] as usize;
        if end < start
            || end > src.len()
            || !src.is_char_boundary(start)
            || !src.is_char_boundary(end)
        {
            return Err(Error::new(
                Span::new(start.min(src.len()), end.min(src.len())),
                "gpu token span is outside the source",
            ));
        }
        let kind = match rec[2] {
            1 => TokenKind::Ident(src[start..end].to_string()),
            2 => {
                let (got, kind) = scan_number(src, start)?;
                if got != end {
                    return Err(Error::new(
                        Span::new(start, end),
                        "gpu number span disagreed with the host parser",
                    ));
                }
                kind
            }
            3 => TokenKind::String(decode_string(src, start, end)?),
            4 => TokenKind::Char(decode_char(src, start, end)?),
            5 => TokenKind::Wild,
            6 => TokenKind::Sym(src[start..end].to_string()),
            32..=68 => keyword_kind(rec[2] - 32)
                .ok_or_else(|| Error::new(Span::new(start, end), "gpu keyword kind is unknown"))?,
            80 => TokenKind::LParen,
            81 => TokenKind::RParen,
            82 => TokenKind::LBrack,
            83 => TokenKind::RBrack,
            84 => TokenKind::LBrace,
            85 => TokenKind::RBrace,
            86 => TokenKind::Comma,
            87 => TokenKind::Semi,
            88 => TokenKind::Dot,
            96 => TokenKind::Equals,
            97 => TokenKind::DArrow,
            98 => TokenKind::Arrow,
            99 => TokenKind::Bar,
            100 => TokenKind::Colon,
            101 => TokenKind::Hash,
            other => {
                return Err(Error::new(
                    Span::new(start, end),
                    format!("gpu token kind {other} is unknown"),
                ));
            }
        };
        tokens.push(Token {
            kind,
            span: Span::new(start, end),
        });
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(src.len(), src.len()),
    });
    Ok(tokens)
}

fn keyword_kind(index: u32) -> Option<TokenKind> {
    Some(match index {
        0 => TokenKind::Abstype,
        1 => TokenKind::And,
        2 => TokenKind::Andalso,
        3 => TokenKind::As,
        4 => TokenKind::Case,
        5 => TokenKind::Datatype,
        6 => TokenKind::Do,
        7 => TokenKind::Else,
        8 => TokenKind::End,
        9 => TokenKind::Exception,
        10 => TokenKind::Fn,
        11 => TokenKind::Fun,
        12 => TokenKind::Handle,
        13 => TokenKind::If,
        14 => TokenKind::In,
        15 => TokenKind::Infix,
        16 => TokenKind::Infixr,
        17 => TokenKind::Let,
        18 => TokenKind::Local,
        19 => TokenKind::Nonfix,
        20 => TokenKind::Of,
        21 => TokenKind::Op,
        22 => TokenKind::Open,
        23 => TokenKind::Orelse,
        24 => TokenKind::Raise,
        25 => TokenKind::Rec,
        26 => TokenKind::Sharing,
        27 => TokenKind::Sig,
        28 => TokenKind::Signature,
        29 => TokenKind::Struct,
        30 => TokenKind::Structure,
        31 => TokenKind::Then,
        32 => TokenKind::Type,
        33 => TokenKind::Val,
        34 => TokenKind::While,
        35 => TokenKind::With,
        36 => TokenKind::Withtype,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<String> {
        lex_cpu(src)
            .unwrap_or_else(|e| panic!("{}: {}", e.message, src))
            .into_iter()
            .filter(|t| t.kind != TokenKind::Eof)
            .map(|t| format!("{:?}", t.kind))
            .collect()
    }

    #[test]
    fn nested_comment_and_string() {
        // A quote inside a comment does not open a string, so `*)` still closes.
        // The inner comment ends at the first closer and the outer one at the next.
        let src = "1 (* (* x \" *) *) + 2";
        let ks = kinds(src);
        assert_eq!(ks, ["Int(1)", "Sym(\"+\")", "Int(2)"]);
    }

    #[test]
    fn comment_markers_inside_string() {
        let src = "\"(* not a comment *)\"";
        let ks = kinds(src);
        assert_eq!(ks.len(), 1);
        assert!(ks[0].starts_with("String"));
    }

    #[test]
    fn numbers_and_symbols() {
        let toks = lex_cpu("~42 ~1.5e~2 :: <= => ->").unwrap();
        assert_eq!(toks[0].kind, TokenKind::Int(-42));
        match &toks[1].kind {
            TokenKind::Real(v) => assert!((*v + 0.015).abs() < 1e-12),
            other => panic!("expected real, got {other:?}"),
        }
        assert_eq!(toks[2].kind, TokenKind::Sym("::".into()));
        assert_eq!(toks[3].kind, TokenKind::Sym("<=".into()));
        assert_eq!(toks[4].kind, TokenKind::DArrow);
        assert_eq!(toks[5].kind, TokenKind::Arrow);
    }

    #[test]
    fn char_and_escapes() {
        let toks = lex_cpu(r#""a\n\065" #"\n" #"\"""#).unwrap();
        assert_eq!(toks[0].kind, TokenKind::String("a\nA".into()));
        assert_eq!(toks[1].kind, TokenKind::Char('\n'));
        assert_eq!(toks[2].kind, TokenKind::Char('"'));
    }

    #[test]
    fn formatting_gap() {
        let src = "\"a\\   \\b\"";
        let toks = lex_cpu(src).unwrap();
        assert_eq!(toks[0].kind, TokenKind::String("ab".into()));
    }

    #[test]
    fn token_starts_match_the_sequential_lexer() {
        let samples = [
            "fun map f nil = nil | map f (h :: t) = f h :: map f t",
            "1.5e~2 + ~42 (* c *) \"a\\n\\   \\b\" #\"\\n\" => -> #",
            "a_b 'a _ (*(* x \" *)*) 0.10 1e2 1. 1e ~~1 +~2 a1 1.2e~3 #\"\\n\"",
            "val x = (1, 2); datatype 'a option = NONE | SOME of 'a",
            "",
            "   \n\t",
            "(* only *)",
        ];
        for src in samples {
            let modes = cpu_modes(src);
            let tokens = tokenize(src, &modes).unwrap_or_else(|err| panic!("{src}: {err:?}"));
            let expected: Vec<usize> = tokens
                .iter()
                .filter(|tok| tok.kind != TokenKind::Eof)
                .map(|tok| tok.span.start as usize)
                .collect();
            let mut got = Vec::new();
            for i in 0..src.len() {
                if is_token_start(src, &modes, i) {
                    got.push(i);
                }
            }
            assert_eq!(got, expected, "{src}");
            let mut at = 0usize;
            for tok in tokens.iter().filter(|tok| tok.kind != TokenKind::Eof) {
                assert_eq!(tok.span.start as usize, expected[at], "{src}");
                at += 1;
                let next = expected.get(at).copied().unwrap_or(src.len());
                assert!(
                    tok.span.end as usize <= next,
                    "{src} token {tok:?} runs into the next start"
                );
            }
        }
    }

    #[test]
    fn keywords() {
        assert_eq!(kinds("fun val if"), ["Fun", "Val", "If"]);
    }
}

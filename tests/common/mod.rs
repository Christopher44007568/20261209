//! Shared test infrastructure: a deterministic RNG, a random JSON
//! generator, and chunking helpers.

#![allow(dead_code)]

pub mod refparse;

use jsonstream::{Event, Parser};

/// A tiny deterministic PRNG (xorshift64*).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Parse a complete input with the streaming parser, feeding `chunks` in
/// order, then finishing.
pub fn parse_chunks(chunks: &[&[u8]]) -> Result<Vec<Event>, jsonstream::Error> {
    let mut p = Parser::new();
    let mut events = Vec::new();
    for c in chunks {
        events.extend(p.feed(c)?);
    }
    events.extend(p.finish()?);
    Ok(events)
}

/// Split `data` into chunks of exactly `size` bytes (last one smaller).
pub fn fixed_chunks(data: &[u8], size: usize) -> Vec<&[u8]> {
    data.chunks(size).collect()
}

/// Split `data` at random boundaries into chunks of 1..=max_len bytes.
pub fn random_chunks<'a>(data: &'a [u8], rng: &mut Rng, max_len: usize) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let n = (1 + rng.below(max_len)).min(data.len() - i);
        out.push(&data[i..i + n]);
        i += n;
    }
    out
}

/// Burst pattern: alternate 1-byte and large chunks.
pub fn burst_chunks(data: &[u8], big: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut small = true;
    while i < data.len() {
        let n = if small { 1 } else { big }.min(data.len() - i);
        out.push(&data[i..i + n]);
        i += n;
        small = !small;
    }
    out
}

/// Generate a random JSON stream of `top` top-level values.
pub fn gen_json(rng: &mut Rng, max_depth: usize, top: usize) -> String {
    let mut s = String::new();
    for _ in 0..top {
        gen_ws(rng, &mut s);
        gen_value(rng, &mut s, max_depth);
        gen_ws(rng, &mut s);
    }
    s
}

fn gen_ws(rng: &mut Rng, s: &mut String) {
    const WS: [char; 4] = [' ', '\t', '\n', '\r'];
    for _ in 0..rng.below(3) {
        s.push(WS[rng.below(4)]);
    }
}

fn gen_value(rng: &mut Rng, s: &mut String, depth: usize) {
    let kinds = if depth == 0 { 5 } else { 8 };
    match rng.below(kinds) {
        0 => s.push_str(if rng.below(2) == 0 { "true" } else { "false" }),
        1 => s.push_str("null"),
        2 => gen_number(rng, s),
        3 | 4 => gen_string(rng, s),
        5 => {
            s.push('[');
            let n = rng.below(5);
            for i in 0..n {
                if i > 0 {
                    s.push(',');
                }
                gen_ws(rng, s);
                gen_value(rng, s, depth - 1);
            }
            gen_ws(rng, s);
            s.push(']');
        }
        _ => {
            s.push('{');
            let n = rng.below(5);
            for i in 0..n {
                if i > 0 {
                    s.push(',');
                }
                gen_ws(rng, s);
                gen_string(rng, s);
                gen_ws(rng, s);
                s.push(':');
                gen_ws(rng, s);
                gen_value(rng, s, depth - 1);
            }
            gen_ws(rng, s);
            s.push('}');
        }
    }
}

fn gen_number(rng: &mut Rng, s: &mut String) {
    if rng.below(3) == 0 {
        s.push('-');
    }
    if rng.below(3) == 0 {
        s.push('0');
    } else {
        s.push(char::from(b'1' + rng.below(9) as u8));
        for _ in 0..rng.below(6) {
            s.push(char::from(b'0' + rng.below(10) as u8));
        }
    }
    if rng.below(2) == 0 {
        s.push('.');
        for _ in 0..1 + rng.below(6) {
            s.push(char::from(b'0' + rng.below(10) as u8));
        }
    }
    if rng.below(3) == 0 {
        s.push(if rng.below(2) == 0 { 'e' } else { 'E' });
        match rng.below(3) {
            0 => s.push('+'),
            1 => s.push('-'),
            _ => {}
        }
        for _ in 0..1 + rng.below(3) {
            s.push(char::from(b'0' + rng.below(10) as u8));
        }
    }
}

fn gen_string(rng: &mut Rng, s: &mut String) {
    s.push('"');
    for _ in 0..rng.below(12) {
        match rng.below(10) {
            0 => {
                const ESC: [char; 8] = ['"', '\\', '/', 'b', 'f', 'n', 'r', 't'];
                s.push('\\');
                s.push(ESC[rng.below(8)]);
            }
            1 => {
                // \uXXXX escape (BMP, excluding surrogates, '"' and '\')
                let mut c = 0x20 + rng.below(0xD800 - 0x20) as u32;
                if c == 0x22 || c == 0x5C {
                    c = 0x41;
                }
                s.push_str(&format!("\\u{:04x}", c));
            }
            2 => {
                let hi = 0xD800 + rng.below(0x400);
                let lo = 0xDC00 + rng.below(0x400);
                s.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
            }
            3 => {
                const SAMPLE: [char; 6] = ['é', '中', '文', '日', '本', '𝄞'];
                s.push(SAMPLE[rng.below(6)]);
            }
            _ => {
                let c = b'a' + rng.below(26) as u8;
                s.push(c as char);
            }
        }
    }
    s.push('"');
}

//! Scalar pretokenizer kernel — the always-compiled fallback and a
//! differential target itself.
//!
//! This is a *fast scalar* implementation (branch-light, table-driven) that
//! is NOT the oracle — `dstok-core::regex::pretokenize` is the oracle. This
//! is the scalar tier of the SIMD dispatch, kept close in spirit to the
//! vectorized kernels so the SIMD-vs-scalar differential test isolates the
//! SIMD work. It must still match the oracle exactly; that is asserted in
//! `dstok-fast`'s differential tests.

use crate::span::{Span, SpanList};

#[inline]
fn cls(b: u8) -> Class {
    match b {
        b'a'..=b'z' | b'A'..=b'Z' => Class::Letter,
        b'0'..=b'9' => Class::Digit,
        b' ' | b'\t' | 0x0b | 0x0c => Class::Space,
        b'\r' | b'\n' => Class::Newline,
        b'\'' => Class::Apostrophe,
        0x00..=0x08 | 0x0e..=0x1f | 0x7f | b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~' => Class::Other,
        _ => Class::Letter, // non-ASCII lead byte → letter (matches oracle table)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class { Letter, Digit, Space, Newline, Apostrophe, Other }

#[inline]
fn utf8_len(b: u8) -> usize {
    if b < 0x80 { 1 } else if b >> 5 == 0b110 { 2 } else if b >> 4 == 0b1110 { 3 } else if b >> 3 == 0b11110 { 4 } else { 1 }
}

/// Fast scalar pretokenizer. Same grammar as the oracle, table-driven.
pub fn pretokenize_scalar(input: &[u8], llama3_digits: bool) -> SpanList {
    let mut out = SpanList::new();
    let mut i = 0usize;
    let n = input.len();
    while i < n {
        let start = i;
        let b = input[i];

        if b == b'\'' && i + 1 < n {
            let n1 = input[i + 1].to_ascii_lowercase();
            if matches!(n1, b'r' | b'v' | b'l') {
                if let Some(n2) = input.get(i + 2) {
                    let n2 = n2.to_ascii_lowercase();
                    if matches!((n1, n2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                        i += 3;
                        out.push(Span { start, end: i });
                        continue;
                    }
                }
            }
            if matches!(n1, b's' | b't' | b'm' | b'd') {
                i += 2;
                out.push(Span { start, end: i });
                continue;
            }
        }

        match cls(b) {
            Class::Letter => {
                let mut j = i + utf8_len(b);
                while j < n && cls(input[j]) == Class::Letter {
                    j += utf8_len(input[j]);
                }
                i = j;
            }
            Class::Digit => {
                let max = if llama3_digits { 2usize } else { usize::MAX };
                let mut j = i + 1;
                let mut run = 1usize;
                while j < n && cls(input[j]) == Class::Digit && run < max {
                    j += 1;
                    run += 1;
                }
                i = j;
            }
            Class::Newline => {
                let mut j = i;
                while j < n && matches!(cls(input[j]), Class::Space | Class::Newline) {
                    j += 1;
                }
                i = j;
            }
            Class::Space => {
                let mut j = i + 1;
                while j < n && cls(input[j]) == Class::Space {
                    j += 1;
                }
                i = j;
            }
            Class::Apostrophe | Class::Other => {
                let mut j = i + 1;
                while j < n && cls(input[j]) == Class::Other {
                    j += 1;
                }
                if j < n && input[j] == b'\r' { j += 1; }
                if j < n && input[j] == b'\n' { j += 1; }
                i = j;
            }
        }
        if i == start {
            i = start + 1; // guarantee progress
        }
        out.push(Span { start, end: i });
    }
    out
}

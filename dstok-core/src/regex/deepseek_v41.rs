//! DeepSeek-V4.1-Flash has the same three Split patterns as V4. Stream the
//! intermediate pieces and specialize the common ASCII case. The original
//! three-pass implementation remains an independent span oracle.

use super::{deepseek_regexes, for_each_onig_span, Span};

/// After added-token extraction, the first V4.1 split isolates numbers.
/// The last split always ends an ASCII letter run before an ASCII nonletter.
/// Both transitions remain boundaries when each half is scanned separately.
/// Give up if neither occurs nearby (e.g. a long uninterrupted letter run).
pub fn split_deepseek_v41_near_middle(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let middle = bytes.len() / 2;
    // Keep both sides substantial, even if the first useful break is far away.
    let end = (bytes.len() - bytes.len() / 4).min(middle + 4096);
    for i in middle.max(1)..end {
        let (a, b) = (bytes[i - 1], bytes[i]);
        if a.is_ascii()
            && b.is_ascii()
            && ((a.is_ascii_alphabetic() && !b.is_ascii_alphabetic())
                || a.is_ascii_digit() != b.is_ascii_digit())
        {
            return Some(text.split_at(i));
        }
    }
    None
}

/// Emit final byte spans for one ordinary segment after added-token extraction.
pub fn for_each_deepseek_v41_flash_span(input: &str, mut emit: impl FnMut(Span)) {
    scan(input, 0, &mut emit);
}

// A single non-ASCII comment should not require regex searches over a
// whole file. Split only at proven pretoken boundaries, with byte offsets
// relative to the original segment. Each child is at most 3/4 of its parent.
fn scan(input: &str, base: usize, emit: &mut impl FnMut(Span)) {
    if input.is_ascii() {
        ascii(input, base, emit);
        return;
    }
    if input.len() >= 128 {
        if let Some((left, right)) = split_deepseek_v41_near_middle(input) {
            scan(left, base, emit);
            scan(right, base + left.len(), emit);
            return;
        }
    }

    let [numbers, cjk, text] = deepseek_regexes();
    // Numbers are isolated before either later split. Neither can subdivide
    // a standalone group of one to three Unicode numbers.
    let mut previous = 0;
    for (start, end) in numbers.find_iter(input) {
        non_numeric(&input[previous..start], base + previous, cjk, text, emit);
        emit(Span {
            start: base + start,
            end: base + end,
        });
        previous = end;
    }
    non_numeric(&input[previous..], base + previous, cjk, text, emit);
}

fn non_numeric(
    part: &str,
    start: usize,
    cjk: &onig::Regex,
    text: &onig::Regex,
    emit: &mut impl FnMut(Span),
) {
    if part.is_ascii() {
        ascii(part, start, emit);
        return;
    }
    for_each_onig_span(part, cjk, |piece| {
        let base = start + piece.start;
        let chunk = &part[piece.start..piece.end];
        if chunk.is_ascii() {
            ascii(chunk, base, emit);
        } else {
            // Kana ranges include punctuation and marks. Even a matched
            // CJK run must go through the final text split.
            for_each_onig_span(chunk, text, |span| {
                emit(Span {
                    start: base + span.start,
                    end: base + span.end,
                });
            });
        }
    });
}

// Classify the current byte and its lookahead once. A zero lookahead
// denotes end of input and cannot match a letter or punctuation.
const LETTER: u8 = 1;
const DIGIT: u8 = 2;
const PUNCT: u8 = 3;
const SPACE: u8 = 4;
const NEWLINE: u8 = 5;
const CONTROL: u8 = 6;
const CLASS: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 128 {
        table[i] = match i as u8 {
            b'A'..=b'Z' | b'a'..=b'z' => LETTER,
            b'0'..=b'9' => DIGIT,
            b'\r' | b'\n' => NEWLINE,
            b' ' | b'\t' | 11 | 12 => SPACE,
            0..=8 | 14..=31 | 127 => CONTROL,
            _ => PUNCT,
        };
        i += 1;
    }
    table
};

// The input is known ASCII. Each addition stays below 256 per byte, so
// carries cannot cross lanes. The two high bits differ exactly for a..z
// after folding case. Inspect eight bytes at once on longer letter runs.
#[inline(always)]
fn after_letters(bytes: &[u8], mut i: usize) -> usize {
    while let Some(chunk) = bytes[i..].first_chunk::<8>() {
        let folded = u64::from_le_bytes(*chunk) | 0x2020_2020_2020_2020;
        let letters = (folded + 0x1f1f_1f1f_1f1f_1f1f) ^ (folded + 0x0505_0505_0505_0505);
        let stop = !letters & 0x8080_8080_8080_8080;
        if stop != 0 {
            return i + stop.trailing_zeros() as usize / 8;
        }
        i += 8;
    }
    while bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
        i += 1;
    }
    i
}

// On ASCII, the CJK split is a no-op. The text alternatives are ordered:
// punctuation + letters, optionally prefixed letters, optionally space-prefixed
// punctuation with newlines, then whitespace. Numbers end the current parent
// piece, which matters for the negative lookahead on trailing whitespace.
#[inline(always)]
fn ascii(input: &str, base: usize, emit: &mut impl FnMut(Span)) {
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        let kind = CLASS[b as usize];
        i += 1;
        let next = bytes.get(i).map_or(0, |&b| CLASS[b as usize]);
        if kind == DIGIT {
            while i - start < 3 && bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        } else if kind == LETTER || (kind != NEWLINE && next == LETTER) {
            i = after_letters(bytes, i);
        } else if kind == PUNCT || (b == b' ' && next == PUNCT) {
            while i < bytes.len() && CLASS[bytes[i] as usize] == PUNCT {
                i += 1;
            }
            while matches!(bytes.get(i), Some(b'\r' | b'\n')) {
                i += 1;
            }
        } else if kind != CONTROL {
            let mut last_newline = None;
            i = start;
            // Skip full blocks of indentation without consuming any newline.
            while bytes[i..].starts_with(b"        ") {
                i += 8;
            }
            while i < bytes.len() && is_space(bytes[i]) {
                if matches!(bytes[i], b'\r' | b'\n') {
                    last_newline = Some(i + 1);
                }
                i += 1;
            }
            if let Some(end) = last_newline {
                i = end;
            } else if i - start > 1 && i < bytes.len() && !bytes[i].is_ascii_digit() {
                i -= 1;
            }
        } else {
            // Unmatched control bytes form a single gap, except for the
            // last one if it can prefix a letter run.
            while i < bytes.len() && bytes[i].is_ascii_control() && !is_space(bytes[i]) {
                i += 1;
            }
            if bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
                i -= 1;
            }
        }
        emit(Span {
            start: base + start,
            end: base + i,
        });
    }
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t'..=b'\r')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(input: &str) {
        let mut reference = Vec::new();
        let mut actual = Vec::new();
        super::super::for_each_deepseek_v4_flash_span(input, |s| reference.push(s));
        for_each_deepseek_v41_flash_span(input, |s| actual.push(s));
        assert_eq!(actual, reference, "input {input:?}");
    }

    #[test]
    fn letter_scan_matches_scalar_at_every_byte_position() {
        for offset in 0..24 {
            for b in 0..=127 {
                let mut input = *b"abCDefghIJklmnopQrSTuvwX";
                input[offset] = b;
                let end = input
                    .iter()
                    .position(|b| !b.is_ascii_alphabetic())
                    .unwrap_or(input.len());
                assert_eq!(after_letters(&input, 0), end);
                assert_eq!(after_letters(&input[..offset], 0), offset);
            }
        }
        for width in 0..=32 {
            check(&format!(
                "x\r\n{}abc{}\t\n  !?\r\n",
                " ".repeat(width),
                " ".repeat(width)
            ));
        }
    }

    #[test]
    fn ascii_matches_all_three_onig_splits() {
        // Every ASCII byte in every pair, plus interactions between matches.
        let mut pairs = String::new();
        for a in 0..=127u8 {
            for b in 0..=127u8 {
                pairs.extend(['1', a as char, b as char, 'x', ' ', a as char, b as char]);
            }
        }
        check(&pairs);
        for input in [
            "",
            "  1234567 8abc9",
            " .abc!abc!!abc!\r\n",
            "\t  \n \r \n  tail\t  ",
            "  \t\x0b\x0cfoo\x00\x00bar\x7f",
            "a_b::c() == 'Hello'\n    ",
        ] {
            check(input);
        }
    }

    #[test]
    fn mixed_scripts_match_all_three_onig_splits() {
        for input in [
            "abc123４５６7²Ⅶ.abc 👩🏽‍💻e\u{301}\r\n  tail",
            "中文かなカナ・ー゛゜\u{3099}゠一龥龦㐀\u{3040}a",
            "  一二三  ４٥६Latin!漢字?!!Ω\t  \n  ",
        ] {
            check(input);
        }
    }

    #[test]
    fn sparse_unicode_preserves_offsets_across_recursive_cuts() {
        let line = "fn foo_134(foo: &str) {   bar(12345, foo) }\r\n";
        for middle in [
            " a\u{301} \u{200d}\t  ４5 ",
            "中文・ガナ🧑🏽‍💻   .ab!cd\r\n ",
            "\x00\x01ÉcoleⅣ1   \t\r x_ ",
        ] {
            for offset in 0..line.len() {
                check(&format!(
                    "{}{}{middle}{}",
                    line.repeat(8),
                    &line[..offset],
                    line.repeat(8)
                ));
            }
        }
        check(&format!("界{}é", "x".repeat(32768)));
    }
}

//! Special-token splitting — the oracle version.
//!
//! Scans the input for the literal bytes of any registered special token and
//! splits the input into alternating `Text` and `Special` segments. The
//! encoder then pretokenizes only the `Text` segments and emits specials
//! verbatim.
//!
//! Safety property: when `split` is false, or when
//! `allow_special_in_text` is false, user text containing a special token's
//! bytes is *never* promoted to that special — it is tokenized as ordinary
//! bytes. The oracle is the reference behavior for this property.

use crate::regex::Span;
use dstok_model::vocab::Symbol;
use dstok_model::TokenId;
use smallvec::SmallVec;
use std::collections::HashSet;
use std::sync::OnceLock;

/// A segment of the input produced by special-token splitting.
#[derive(Debug, Clone)]
pub enum Segment<'a> {
    /// Ordinary text to be pretokenized + BPE-merged.
    Text { bytes: &'a [u8], offset: usize },
    /// A verbatim special token: its id + the byte span it occupied.
    Special {
        id: TokenId,
        span: Span,
        is_special: bool,
    },
}

/// Split `input` into Text/Special segments.
///
/// `split`: whether to recognize special tokens at all. When false, the whole
/// input is one Text segment (the special-token-safety property: literals are
/// never promoted unless explicitly enabled).
pub fn split_specials<'a>(
    vocab: &dstok_model::Vocab,
    input: &'a [u8],
    split: bool,
    profile: dstok_model::TokenizerProfile,
) -> SmallVec<[Segment<'a>; 8]> {
    let mut out = SmallVec::new();
    if !split {
        out.push(Segment::Text {
            bytes: input,
            offset: 0,
        });
        return out;
    }

    if !matches!(profile, dstok_model::TokenizerProfile::Synthetic) {
        return split_with_fixed_profile_matcher(vocab, input, profile);
    }

    split_with_fallback(vocab, input)
}

struct AddedMatcher {
    automaton: aho_corasick::AhoCorasick,
    ids: Vec<TokenId>,
    special_ids: HashSet<TokenId>,
}

fn fixed_matcher(
    vocab: &dstok_model::Vocab,
    profile: dstok_model::TokenizerProfile,
) -> &'static AddedMatcher {
    static GLM52: OnceLock<AddedMatcher> = OnceLock::new();
    static DEEPSEEK_V4_FLASH: OnceLock<AddedMatcher> = OnceLock::new();
    static DEEPSEEK_V41_FLASH: OnceLock<AddedMatcher> = OnceLock::new();
    static QWEN38_27B: OnceLock<AddedMatcher> = OnceLock::new();
    let slot = match profile {
        dstok_model::TokenizerProfile::Glm52 => &GLM52,
        dstok_model::TokenizerProfile::DeepSeekV4Flash => &DEEPSEEK_V4_FLASH,
        dstok_model::TokenizerProfile::DeepSeekV41Flash => &DEEPSEEK_V41_FLASH,
        dstok_model::TokenizerProfile::Qwen38_27B => &QWEN38_27B,
        dstok_model::TokenizerProfile::Synthetic => unreachable!(),
    };
    slot.get_or_init(|| {
        let mut added: Vec<_> = vocab
            .added_map()
            .iter()
            .map(|(symbol, id)| (*id, symbol.as_slice().to_vec()))
            .collect();
        added.sort_by_key(|(id, _)| *id);
        let ids = added.iter().map(|(id, _)| *id).collect();
        let patterns: Vec<&[u8]> = added.iter().map(|(_, symbol)| symbol.as_slice()).collect();
        AddedMatcher {
            automaton: aho_corasick::AhoCorasickBuilder::new()
                .match_kind(aho_corasick::MatchKind::LeftmostLongest)
                .build(patterns)
                .expect("pinned-profile added-token automaton"),
            ids,
            special_ids: vocab.special_map().values().copied().collect(),
        }
    })
}

/// Stream only added-token boundaries from the pinned V4.1 matcher. Count
/// callers need neither the token IDs nor the decoding flags.
pub fn deepseek_v41_added_spans<'a>(
    vocab: &dstok_model::Vocab,
    input: &'a [u8],
) -> impl Iterator<Item = Span> + 'a {
    let matcher = &fixed_matcher(vocab, dstok_model::TokenizerProfile::DeepSeekV41Flash).automaton;
    let mut offset = 0;
    std::iter::from_fn(move || {
        // All V4.1 markers begin with '<' or the fullwidth vertical bar.
        // Skip generic type brackets and comparisons in source code.
        let start = memchr::memchr2_iter(b'<', 0xef, &input[offset..])
            .map(|i| i + offset)
            .find(|&i| match input[i] {
                b'<' => matches!(input.get(i + 1), Some(0xef | b'|' | b'/' | b't' | b'd')),
                _ => input[i..].starts_with("｜DSML｜".as_bytes()),
            })?;
        // The automaton still selects the earliest, longest full match.
        let m = matcher.find(aho_corasick::Input::new(input).span(start..input.len()))?;
        offset = m.end();
        Some(Span {
            start: m.start(),
            end: offset,
        })
    })
}

fn split_with_fixed_profile_matcher<'a>(
    vocab: &dstok_model::Vocab,
    input: &'a [u8],
    profile: dstok_model::TokenizerProfile,
) -> SmallVec<[Segment<'a>; 8]> {
    let matcher = fixed_matcher(vocab, profile);
    let mut output = SmallVec::new();
    let mut previous = 0;
    for matched in matcher.automaton.find_iter(input) {
        if previous < matched.start() {
            output.push(Segment::Text {
                bytes: &input[previous..matched.start()],
                offset: previous,
            });
        }
        let id = matcher.ids[matched.pattern().as_usize()];
        output.push(Segment::Special {
            id,
            span: Span {
                start: matched.start(),
                end: matched.end(),
            },
            is_special: matcher.special_ids.contains(&id),
        });
        previous = matched.end();
    }
    if previous < input.len() {
        output.push(Segment::Text {
            bytes: &input[previous..],
            offset: previous,
        });
    }
    if output.is_empty() {
        output.push(Segment::Text {
            bytes: &[],
            offset: 0,
        });
    }
    output
}

fn split_with_fallback<'a>(
    vocab: &dstok_model::Vocab,
    input: &'a [u8],
) -> SmallVec<[Segment<'a>; 8]> {
    let mut out = SmallVec::new();
    // Collect (symbol bytes, flagged id) for each special, sorted by length
    // descending so the longest match wins at any position (HF semantics: the
    // tokenizer is configured with a specific special-token set; ties broken
    // by longest, then by first registration).
    let mut specials: Vec<(&Symbol, TokenId)> =
        vocab.added_map().iter().map(|(s, id)| (s, *id)).collect();
    specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let mut i = 0usize;
    let n = input.len();
    let mut text_start = 0usize;

    while i < n {
        let mut matched: Option<(usize, TokenId)> = None;
        for (sym, id) in &specials {
            let m = sym.len();
            if m > 0 && i + m <= n && &input[i..i + m] == sym.as_slice() {
                matched = Some((m, *id));
                break;
            }
        }
        if let Some((m, id)) = matched {
            // flush preceding text
            if i > text_start {
                out.push(Segment::Text {
                    bytes: &input[text_start..i],
                    offset: text_start,
                });
            }
            let is_special = vocab
                .special_map()
                .values()
                .any(|candidate| *candidate == id);
            out.push(Segment::Special {
                id,
                span: Span {
                    start: i,
                    end: i + m,
                },
                is_special,
            });
            i += m;
            text_start = i;
        } else {
            i += 1;
        }
    }
    if text_start < n {
        out.push(Segment::Text {
            bytes: &input[text_start..n],
            offset: text_start,
        });
    }
    if out.is_empty() {
        out.push(Segment::Text {
            bytes: &[],
            offset: 0,
        });
    }
    out
}

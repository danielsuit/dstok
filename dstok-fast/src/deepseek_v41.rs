//! V4.1 Flash request-local lookups. Count-only calls retain just lengths,
//! so short pretokens need no shared-cache insertion or boxed token runs.

use crate::cache::{get_or_compute, CacheStats};
use dstok_model::{Artifact, TokenId};

const LONG: usize = 256;
const SHORT: usize = 2048;
const KEY_MASK: u64 = (1 << 60) - 1;

#[inline(always)]
fn short_index(key: u64) -> usize {
    (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - SHORT.ilog2())) as usize
}

// For 3..=7 bytes the entire key, its length and a token count fit in one
// word. The head and tail overlap for short inputs, with identical bytes.
#[inline]
fn short_key(bytes: &[u8]) -> u64 {
    let data = if let [a, b, c] = bytes {
        u32::from_le_bytes([*a, *b, *c, 0]) as u64
    } else {
        let head = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let tail = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        head as u64 | ((tail as u64) << ((bytes.len() - 4) * 8))
    };
    data | ((bytes.len() as u64) << 56)
}

pub(crate) use dstok_core::regex::split_deepseek_v41_near_middle as split_near_middle;

/// All ordinary tokens in the pinned V4.1 vocabulary are reachable from their
/// own bytes by ranked BPE. The exhaustive oracle test checks this property,
/// which is not implied by the presence of a token in an arbitrary BPE vocab.
/// IDs 0..3 and 128000 onwards are added tokens, handled before this step.
#[inline(always)]
fn single(artifact: &Artifact, bytes: &[u8]) -> Option<TokenId> {
    if let [byte] = bytes {
        return artifact.vocab.id_of_byte(*byte);
    }
    if bytes.len() > 32 {
        return None;
    }
    artifact.vocab.flash_word(bytes)
}

/// A collision is just a miss. Keys borrow the full input slice and the
/// artifact is fixed for the lifetime of this lookup.
struct LocalTable<'a, T, const N: usize> {
    slots: [Option<(&'a [u8], T)>; N],
}

impl<'a, T, const N: usize> LocalTable<'a, T, N> {
    fn new() -> Self {
        Self {
            slots: [const { None }; N],
        }
    }

    #[inline]
    fn lookup(
        &mut self,
        bytes: &'a [u8],
        stats: Option<&mut CacheStats>,
        compute: impl FnOnce(Option<&mut CacheStats>) -> T,
    ) -> &T {
        let first = slot_index::<N>(bytes);
        let mut index = first;
        // A collision between two common words must not force BPE on each
        // occurrence. Probe up to four slots, keeping the search bounded.
        for distance in 0..4 {
            index = (first + distance) % N;
            match &self.slots[index] {
                None => break,
                Some((key, _)) if *key == bytes => {
                    if let Some(stats) = stats {
                        stats.hits += 1;
                    }
                    return &self.slots[index].as_ref().unwrap().1;
                }
                _ if bytes.len() > 64 => break,
                _ => {}
            }
        }
        &self.slots[index].insert((bytes, compute(stats))).1
    }
}

// Use a few bytes to select a slot. The first and last four bytes overlap
// for short strings, which is fine since the hash never decides equality.
#[inline]
fn slot_index<const N: usize>(bytes: &[u8]) -> usize {
    let key = match bytes {
        [] => return 0,
        [a] => *a as u64,
        [a, b] => u16::from_le_bytes([*a, *b]) as u64,
        [a, b, c] => u32::from_le_bytes([*a, *b, *c, 0]) as u64,
        // Keep at most one unusually large token run alive across lookups.
        b if b.len() > 64 => return 0,
        b => {
            let head = u32::from_le_bytes(b[..4].try_into().unwrap());
            let tail = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap());
            (u64::from(tail) << 32) | u64::from(head)
        }
    };
    (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - N.ilog2())) as usize
}

// Each run starts immediately after a numeric split (or at the start of
// the range) and ends before the next number.
#[derive(Clone, Copy)]
struct TextRun<'a> {
    bytes: &'a [u8],
    count: usize,
    start: usize,
    before: usize,
}

// Two ASCII periods have identical counts when only the values of digits
// differ. Compare all bytes to let the compiler vectorize the reduction.
#[inline]
fn same_pattern(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let mut diff = 0;
    for (&x, &y) in a.iter().zip(b) {
        diff |= if x.is_ascii_digit() & y.is_ascii_digit() {
            0
        } else {
            x ^ y
        };
    }
    diff == 0
}

// Called only on ASCII. Adding 128 - '0' sets the high bit at '0'
// and above, and 128 - ':' sets it after '9'. No byte can overflow.
#[inline]
fn before_digit(bytes: &[u8]) -> usize {
    let mut i = 0;
    while let Some(chunk) = bytes[i..].first_chunk::<8>() {
        let x = u64::from_le_bytes(*chunk);
        let digits =
            ((x + 0x5050_5050_5050_5050) ^ (x + 0x4646_4646_4646_4646)) & 0x8080_8080_8080_8080;
        if digits != 0 {
            return i + digits.trailing_zeros() as usize / 8;
        }
        i += 8;
    }
    while i < bytes.len() && !bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

pub(crate) struct FlashCounts<'a> {
    artifact: &'a Artifact,
    short: [u64; SHORT],
    long: LocalTable<'a, usize, LONG>,
    local_only: bool,
    previous_ascii: Option<(&'a [u8], usize)>,
}

impl<'a> FlashCounts<'a> {
    pub(crate) fn new(artifact: &'a Artifact) -> Self {
        Self {
            artifact,
            short: [0; SHORT],
            long: LocalTable::new(),
            local_only: false,
            previous_ascii: None,
        }
    }

    pub(crate) fn local_only(artifact: &'a Artifact) -> Self {
        Self {
            local_only: true,
            ..Self::new(artifact)
        }
    }

    /// The first pinned split isolates every run of numbers into groups
    /// of at most three digits. Each ASCII group is one vocabulary token.
    /// Repeated surrounding text can skip both later splits and BPE when
    /// the bytes *and* the end of the nonnumeric span agree.
    pub(crate) fn count_text(&mut self, text: &'a str, stats: &mut CacheStats) -> usize {
        if text.len() < 64 {
            return self.count_spans(text, stats);
        }
        // Long structured records may be separated by short role markers.
        // The previous record was ASCII, so an exact pattern match also
        // proves that the current record contains no Unicode numbers.
        if text.len() >= 512 {
            if let Some((previous, count)) = self.previous_ascii {
                if previous.len() == text.len() && same_pattern(previous, text.as_bytes()) {
                    return count;
                }
            }
        }
        if !text.is_ascii() {
            // A few Unicode characters should not send an entire source
            // file through Oniguruma. Isolate them at the same proven
            // boundaries as the parallel counter, sharing the local table.
            if let Some((left, right)) = split_near_middle(text) {
                return self.count_text(left, stats) + self.count_text(right, stats);
            }
            return self.count_spans(text, stats);
        }

        if text.len() < 512 {
            return self.count_spans(text, stats);
        }
        let count = self.count_ascii(text, stats);
        self.previous_ascii = Some((text.as_bytes(), count));
        count
    }

    fn count_ascii(&mut self, text: &'a str, stats: &mut CacheStats) -> usize {
        let mut runs: [Option<TextRun>; 64] = [None; 64];
        let mut total = 0;
        // Stay on byte slices while skipping known runs. Only materialize
        // a str at misses, where the scanner needs one.
        let mut bytes = text.as_bytes();
        while let Some(prefix) = bytes.first_chunk::<4>() {
            if prefix[0].is_ascii_digit() {
                // The common one-to-three-digit group needs no search.
                let digits = if !prefix[1].is_ascii_digit() {
                    1
                } else if !prefix[2].is_ascii_digit() {
                    2
                } else if !prefix[3].is_ascii_digit() {
                    3
                } else {
                    4 + bytes[4..].iter().take_while(|b| b.is_ascii_digit()).count()
                };
                total += digits.div_ceil(3);
                bytes = &bytes[digits..];
                continue;
            }
            if prefix[1].is_ascii_digit() {
                total += 1;
                bytes = &bytes[1..];
                continue;
            }
            let index = (u32::from_le_bytes(*prefix).wrapping_mul(0x9e3779b9) >> 26) as usize;
            let start = text.len() - bytes.len();
            if let Some(run) = &mut runs[index] {
                let key = run.bytes;
                if bytes.starts_with(key) && bytes.get(key.len()).is_none_or(u8::is_ascii_digit) {
                    // The preceding occurrence suggests a period in formatted
                    // text. Bound failed probes and verify the entire period
                    // and its right edge before reusing the count.
                    let width = start - run.start;
                    if key.len() >= 32 && width <= 512 {
                        let pattern = &text.as_bytes()[run.start..start];
                        let increment = total - run.before;
                        let initial = bytes.len();
                        while bytes.len() >= width
                            && bytes.get(width).is_none_or(|b| !b.is_ascii_digit())
                            && same_pattern(pattern, &bytes[..width])
                        {
                            total += increment;
                            bytes = &bytes[width..];
                        }
                        if initial != bytes.len() {
                            continue;
                        }
                    }
                    run.start = start;
                    run.before = total;
                    total += run.count;
                    bytes = &bytes[key.len()..];
                    continue;
                }
            }
            let end = before_digit(bytes);
            let count = self.count_spans(&text[start..start + end], stats);
            runs[index] = Some(TextRun {
                bytes: &bytes[..end],
                count,
                start,
                before: total,
            });
            total += count;
            bytes = &bytes[end..];
        }
        total + self.count_spans(&text[text.len() - bytes.len()..], stats)
    }

    fn count_spans(&mut self, text: &'a str, stats: &mut CacheStats) -> usize {
        crate::encode::count_spans(self.artifact, text, |bytes| self.count(bytes, stats))
    }

    #[inline(always)]
    fn count(&mut self, bytes: &'a [u8], stats: &mut CacheStats) -> usize {
        if bytes.len() == 1 {
            return 1;
        }
        if bytes.len() == 2 {
            return count_uncached(self.artifact, bytes);
        }
        if bytes.len() <= 7 {
            let key = short_key(bytes);
            let index = short_index(key);
            let cached = self.short[index];
            if cached & KEY_MASK == key {
                stats.hits += 1;
                return (cached >> 60) as usize;
            }
            stats.misses += 1;
            let count = count_uncached(self.artifact, bytes);
            self.short[index] = key | ((count as u64) << 60);
            return count;
        }
        let local_only = self.local_only;
        let artifact = self.artifact;
        *self.long.lookup(bytes, Some(stats), |stats| {
            if !local_only && bytes.len() > 32 {
                return get_or_compute(artifact, bytes, stats).len();
            }
            if let Some(stats) = stats {
                stats.misses += 1;
            }
            count_uncached(artifact, bytes)
        })
    }
}

#[inline(always)]
pub(crate) fn count_uncached(artifact: &Artifact, bytes: &[u8]) -> usize {
    if let [a, b] = bytes {
        let left = artifact
            .vocab
            .id_of_byte(*a)
            .expect("pinned byte vocabulary");
        let right = artifact
            .vocab
            .id_of_byte(*b)
            .expect("pinned byte vocabulary");
        return if artifact.merges.rule(left, right).is_some() {
            1
        } else {
            2
        };
    }
    if single(artifact, bytes).is_some() {
        1
    } else if let [a, b, c] = bytes {
        // A single-token result has already been ruled out. Any initial
        // merge therefore leaves exactly two IDs.
        let id = |b| {
            artifact
                .vocab
                .id_of_byte(b)
                .expect("pinned byte vocabulary")
        };
        let middle = id(*b);
        if artifact.merges.rule(id(*a), middle).is_some()
            || artifact.merges.rule(middle, id(*c)).is_some()
        {
            2
        } else {
            3
        }
    } else if bytes.len() <= 32 {
        merge_short(artifact, bytes, &mut [0; 32])
    } else {
        dstok_core::bpe_merge_pretoken(artifact, bytes).0.len()
    }
}

// The pinned Flash merge results are ordered by rank. After a merge, only
// two pairs change. New pairs have higher ranks than the pair just merged,
// so choosing the leftmost minimum preserves the core merge order.
fn merge_short(artifact: &Artifact, bytes: &[u8], ids: &mut [TokenId; 32]) -> usize {
    let rule = |a, b| artifact.merges.rule(a, b).map_or(u32::MAX, |(_, id)| id);
    let mut pairs = [u32::MAX; 32];
    let mut len = bytes.len();
    for (i, &byte) in bytes.iter().enumerate() {
        ids[i] = artifact
            .vocab
            .id_of_byte(byte)
            .expect("pinned byte vocabulary");
        if i > 0 {
            pairs[i - 1] = rule(ids[i - 1], ids[i]);
        }
    }
    while len > 1 {
        let mut best = u32::MAX;
        let mut index = 0;
        for (i, &result) in pairs[..len - 1].iter().enumerate() {
            if result < best {
                best = result;
                index = i;
            }
        }
        if best == u32::MAX {
            break;
        }
        len -= 1;
        ids[index] = best;
        if index > 0 {
            pairs[index - 1] = rule(ids[index - 1], best);
        }
        if index + 1 < len {
            // Copy a full register for small tails. Only entries below
            // len are live, and every lane in these local arrays is initialized.
            if len <= 9 && len - index <= 5 {
                ids.copy_within(index + 2..index + 6, index + 1);
                pairs.copy_within(index + 2..index + 6, index + 1);
            } else {
                ids.copy_within(index + 2..len + 1, index + 1);
                pairs.copy_within(index + 2..len, index + 1);
            }
            pairs[index] = rule(best, ids[index + 1]);
        }
    }
    len
}

// The output already owns each run of IDs. Keep indices into that
// append-only vector so a reallocation cannot invalidate a cached run.
pub(crate) struct FlashIds<'a> {
    artifact: &'a Artifact,
    short: [(u64, usize); SHORT],
    runs: LocalTable<'a, std::ops::Range<usize>, LONG>,
    pub(crate) ids: Vec<TokenId>,
}

impl<'a> FlashIds<'a> {
    pub(crate) fn new(artifact: &'a Artifact, capacity: usize) -> Self {
        Self {
            artifact,
            short: [(0, 0); SHORT],
            runs: LocalTable::new(),
            ids: Vec::with_capacity(capacity),
        }
    }

    #[inline(always)]
    pub(crate) fn append(&mut self, bytes: &'a [u8]) {
        let out = &mut self.ids;
        if let [b] = bytes {
            out.push(
                self.artifact
                    .vocab
                    .id_of_byte(*b)
                    .expect("pinned byte vocabulary"),
            );
            return;
        }
        if let [a, b] = bytes {
            let id = |b| {
                self.artifact
                    .vocab
                    .id_of_byte(b)
                    .expect("pinned byte vocabulary")
            };
            let (a, b) = (id(*a), id(*b));
            if let Some((_, merged)) = self.artifact.merges.rule(a, b) {
                out.push(merged);
            } else {
                out.extend_from_slice(&[a, b]);
            }
            return;
        }
        let start = out.len();
        let artifact = self.artifact;
        if bytes.len() <= 7 {
            let key = short_key(bytes);
            let slot = &mut self.short[short_index(key)];
            if slot.0 & KEY_MASK == key {
                let len = (slot.0 >> 60) as usize;
                if len == 1 {
                    out.push(out[slot.1]);
                } else {
                    out.extend_from_within(slot.1..slot.1 + len);
                }
            } else {
                append_uncached(artifact, bytes, out);
                *slot = (key | (((out.len() - start) as u64) << 60), start);
            }
            return;
        }
        let run = self.runs.lookup(bytes, None, |_| {
            append_uncached(artifact, bytes, out);
            start..out.len()
        });
        if run.start < start {
            if run.len() == 1 {
                out.push(out[run.start]);
            } else {
                out.extend_from_within(run.clone());
            }
        }
    }
}

#[inline]
fn append_uncached(artifact: &Artifact, bytes: &[u8], out: &mut Vec<TokenId>) {
    if let Some(id) = single(artifact, bytes) {
        out.push(id);
    } else if bytes.len() <= 32 {
        let mut ids = [0; 32];
        let len = merge_short(artifact, bytes, &mut ids);
        out.extend_from_slice(&ids[..len]);
    } else {
        out.extend_from_slice(&get_or_compute(artifact, bytes, None).ids);
    }
}

#[cfg(test)]
mod tests {
    use super::{before_digit, short_index, short_key, split_near_middle, KEY_MASK};
    use dstok_core::regex::for_each_deepseek_v41_flash_span;
    use proptest::prelude::*;

    fn spans(input: &str) -> Vec<&str> {
        let mut pieces = Vec::new();
        for_each_deepseek_v41_flash_span(input, |span| {
            pieces.push(&input[span.start..span.end]);
        });
        pieces
    }

    #[test]
    fn digit_scan_matches_scalar_at_every_byte_position() {
        let mut bytes = [b'X'; 32];
        for len in 0..=bytes.len() {
            assert_eq!(before_digit(&bytes[..len]), len);
            for offset in 0..len {
                for b in 0..=127 {
                    bytes[offset] = b;
                    assert_eq!(
                        before_digit(&bytes[..len]),
                        if b.is_ascii_digit() { offset } else { len }
                    );
                }
                bytes[offset] = b'X';
            }
        }
    }

    #[test]
    fn short_id_keys_preserve_bytes_length_and_count() {
        for len in 3..=7 {
            for fill in [0, 1, 127, 255] {
                let bytes = [fill; 7];
                let key = short_key(&bytes[..len]);
                assert_eq!((key >> 56) as usize, len);
                assert_eq!(key.to_le_bytes()[..len], bytes[..len]);
                for count in 1..=len {
                    let entry = key | ((count as u64) << 60);
                    assert_eq!(entry & KEY_MASK, key);
                    assert_eq!((entry >> 60) as usize, count);
                    assert!(short_index(key) < super::SHORT);
                }
            }
        }
    }

    proptest! {
        #[test]
        fn parallel_split_preserves_every_span(input in prop_oneof![
            "[\\x00-\\x7f]{8,256}", ".{8,128}", "[a-z0-9 .!_一-龥９α\\r\\n]{8,128}",
        ]) {
            if let Some((left, right)) = split_near_middle(&input) {
                let mut parts = spans(left);
                parts.extend(spans(right));
                prop_assert_eq!(parts, spans(&input));
            }
        }
    }
}

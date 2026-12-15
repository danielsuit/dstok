//! Exact cached and pretoken-boundary-parallel encoding.

use crate::cache::{
    get_or_compute, get_or_compute_segment_count, use_flash_runs, CacheStats, TokenRun,
};
use crate::deepseek_v41::{FlashCounts, FlashIds};
use dstok_core::{Offset, Piece, Segment};
use dstok_model::{Artifact, TokenId, TokenizerProfile, Truncation};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::sync::Arc;

pub use dstok_core::Encoding;

#[derive(Clone)]
enum EncodedPiece {
    Added {
        id: TokenId,
        start: usize,
        end: usize,
        is_special: bool,
    },
    Pretoken {
        start: usize,
        run: Arc<TokenRun>,
    },
}

pub fn encode(artifact: &Artifact, text: &str) -> Encoding {
    encode_exact(artifact, text, 1, None)
}

pub fn encode_parallel(artifact: &Artifact, text: &str, threads: usize) -> Encoding {
    encode_exact(artifact, text, threads.max(1), None)
}

pub fn encode_with_stats(artifact: &Artifact, text: &str) -> (Encoding, CacheStats) {
    let mut stats = CacheStats::default();
    let encoding = encode_exact(artifact, text, 1, Some(&mut stats));
    (encoding, stats)
}

fn encode_exact(
    artifact: &Artifact,
    text: &str,
    threads: usize,
    mut stats: Option<&mut CacheStats>,
) -> Encoding {
    if artifact.config.profile == TokenizerProfile::Qwen38_27B {
        return dstok_core::encode(artifact, text);
    }
    let pieces = dstok_core::plan_pieces(artifact, text);
    let encoded = if threads <= 1 || pieces.len() <= 1 {
        pieces
            .iter()
            .map(|piece| encode_piece(artifact, text, *piece, stats.as_deref_mut()))
            .collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            pieces
                .par_iter()
                .map(|piece| encode_piece(artifact, text, *piece, None))
                .collect()
        })
    };
    collect_encoding(artifact, text, encoded)
}

fn encode_piece(
    artifact: &Artifact,
    text: &str,
    piece: Piece,
    stats: Option<&mut CacheStats>,
) -> EncodedPiece {
    match piece {
        Piece::Added {
            id,
            start,
            end,
            is_special,
        } => EncodedPiece::Added {
            id,
            start,
            end,
            is_special,
        },
        Piece::Pretoken { start, end } => EncodedPiece::Pretoken {
            start,
            run: get_or_compute(artifact, &text.as_bytes()[start..end], stats),
        },
    }
}

fn collect_encoding(artifact: &Artifact, text: &str, pieces: Vec<EncodedPiece>) -> Encoding {
    let capacity = pieces
        .iter()
        .map(|piece| match piece {
            EncodedPiece::Added { .. } => 1,
            EncodedPiece::Pretoken { run, .. } => run.ids.len(),
        })
        .sum();
    let mut ids = Vec::with_capacity(capacity);
    let mut offsets: SmallVec<[Offset; 64]> = SmallVec::with_capacity(capacity);
    let mut specials = Vec::with_capacity(capacity);
    for piece in pieces {
        match piece {
            EncodedPiece::Added {
                id,
                start,
                end,
                is_special,
            } => {
                ids.push(id);
                offsets.push(Offset { start, end });
                specials.push(is_special);
            }
            EncodedPiece::Pretoken { start, run } => {
                let mut position = start;
                for (&id, &length) in run.ids.iter().zip(run.byte_lens.iter()) {
                    ids.push(id);
                    offsets.push(dstok_core::encode::utf8_aligned_offset(
                        text,
                        position,
                        position + length,
                    ));
                    specials.push(false);
                    position += length;
                }
            }
        }
    }
    truncate(artifact, &mut ids, &mut offsets, &mut specials);
    Encoding {
        ids,
        offsets,
        specials,
    }
}

pub fn encode_ids_only(artifact: &Artifact, text: &str) -> Vec<TokenId> {
    if artifact.config.profile == TokenizerProfile::DeepSeekV41Flash {
        return flash_ids(artifact, text, 8);
    }
    let mut ids = encode_ids_streaming(artifact, text);
    ids.truncate(truncate_count(artifact, ids.len()));
    ids
}

pub fn encode_ids_only_into(artifact: &Artifact, text: &str, output: &mut Vec<TokenId>) {
    let ids = encode_ids_only(artifact, text);
    output.extend_from_slice(&ids);
}

pub fn encode_ids_only_parallel(artifact: &Artifact, text: &str, threads: usize) -> Vec<TokenId> {
    if artifact.config.profile == TokenizerProfile::DeepSeekV41Flash {
        return flash_ids(artifact, text, threads);
    }
    if artifact.config.profile == TokenizerProfile::Qwen38_27B {
        return dstok_core::encode_to_ids(artifact, text);
    }
    if threads <= 1 {
        return encode_ids_only(artifact, text);
    }
    let pieces = dstok_core::plan_pieces(artifact, text);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");
    let encoded: Vec<EncodedPiece> = pool.install(|| {
        pieces
            .par_iter()
            .map(|piece| encode_piece(artifact, text, *piece, None))
            .collect()
    });
    collect_ids(artifact, encoded)
}

// Like count_once, each range starts at whitespace following an ASCII
// letter or digit. Collect ranges in input order and truncate only once.
fn flash_ids(artifact: &Artifact, text: &str, threads: usize) -> Vec<TokenId> {
    let workers = flash_workers(text.len(), threads);
    let mut ids = if workers == 1 {
        encode_ids_streaming(artifact, text)
    } else {
        let step = text.len().div_ceil(workers * 4).max(8 * 1024);
        let cuts = flash_cuts(text, step, true);
        let parts: Vec<_> = flash_pool(workers).install(|| {
            cuts.par_windows(2)
                .map(|w| encode_ids_streaming(artifact, &text[w[0]..w[1]]))
                .collect()
        });
        let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            out.extend_from_slice(&part);
        }
        out
    };
    ids.truncate(truncate_count(artifact, ids.len()));
    ids
}

fn encode_ids_streaming(artifact: &Artifact, text: &str) -> Vec<TokenId> {
    if artifact.config.profile == TokenizerProfile::Qwen38_27B {
        return dstok_core::encode_to_ids(artifact, text);
    }
    let capacity = text.len() / 3 + 8;
    if use_flash_runs(artifact) {
        let mut local = FlashIds::new(artifact, capacity);
        dstok_core::for_each_piece(artifact, text, |piece| match piece {
            Piece::Added { id, .. } => local.ids.push(id),
            Piece::Pretoken { start, end } => local.append(&text.as_bytes()[start..end]),
        });
        return local.ids;
    }
    let mut ids = Vec::with_capacity(capacity);
    dstok_core::for_each_piece(artifact, text, |piece| match piece {
        Piece::Added { id, .. } => ids.push(id),
        Piece::Pretoken { start, end } => {
            ids.extend_from_slice(
                &get_or_compute(artifact, &text.as_bytes()[start..end], None).ids,
            );
        }
    });
    ids
}

fn collect_ids(artifact: &Artifact, pieces: Vec<EncodedPiece>) -> Vec<TokenId> {
    let capacity = pieces
        .iter()
        .map(|piece| match piece {
            EncodedPiece::Added { .. } => 1,
            EncodedPiece::Pretoken { run, .. } => run.ids.len(),
        })
        .sum();
    let mut ids = Vec::with_capacity(capacity);
    for piece in pieces {
        match piece {
            EncodedPiece::Added { id, .. } => ids.push(id),
            EncodedPiece::Pretoken { run, .. } => ids.extend_from_slice(&run.ids),
        }
    }
    let max = match artifact.config.truncation {
        Truncation::None => ids.len(),
        Truncation::LongestFirst { max_length } | Truncation::OnlyFirst { max_length } => {
            max_length
        }
    };
    ids.truncate(max);
    ids
}

pub fn encode_batch(artifact: &Artifact, texts: &[&str], threads: usize) -> Vec<Encoding> {
    if threads <= 1 || texts.len() <= 1 {
        return texts.iter().map(|text| encode(artifact, text)).collect();
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");
    pool.install(|| {
        texts
            .par_iter()
            .map(|text| encode(artifact, text))
            .collect()
    })
}

pub fn encode_ids_only_batch(
    artifact: &Artifact,
    texts: &[&str],
    threads: usize,
) -> Vec<Vec<TokenId>> {
    encode_batch(artifact, texts, threads)
        .into_iter()
        .map(|encoding| encoding.ids)
        .collect()
}

pub fn encode_batch_with_stats(artifact: &Artifact, texts: &[&str]) -> Vec<(Encoding, CacheStats)> {
    texts
        .iter()
        .map(|text| encode_with_stats(artifact, text))
        .collect()
}

/// True count-only API: no full output ID/offset/mask vectors are retained.
pub fn count(artifact: &Artifact, text: &str) -> usize {
    count_with_stats(artifact, text).0
}

pub fn count_with_stats(artifact: &Artifact, text: &str) -> (usize, CacheStats) {
    if artifact.config.profile == TokenizerProfile::Qwen38_27B {
        return (dstok_core::count(artifact, text), CacheStats::default());
    }
    let segments = dstok_core::split_specials(
        &artifact.vocab,
        text.as_bytes(),
        artifact.config.split_specials,
        artifact.config.profile,
    );
    let mut stats = CacheStats::default();
    let mut local = None;
    let mut total = 0;
    for segment in segments {
        total += match segment {
            Segment::Special { .. } => 1,
            Segment::Text { bytes, offset } => count_segment(
                artifact,
                &text[offset..offset + bytes.len()],
                &mut local,
                &mut stats,
                None,
            ),
        };
    }
    (truncate_count(artifact, total), stats)
}

// A pinned V4.1 marker cannot contain whitespace. For independent counts
// also require that the preceding letter or digit ends a pretoken there.
// A failed search just leaves a larger range for one worker.
fn flash_cuts(text: &str, step: usize, independent: bool) -> Vec<usize> {
    let mut cuts = vec![0];
    let bytes = text.as_bytes();
    for start in (step..bytes.len()).step_by(step) {
        let end = (start + 4096).min(bytes.len());
        if let Some(i) = (start..end).find(|&i| {
            bytes[i].is_ascii_whitespace() && (!independent || bytes[i - 1].is_ascii_alphanumeric())
        }) {
            cuts.push(i);
        }
    }
    cuts.push(bytes.len());
    cuts
}

// No added token in the pinned V4.1 artifact contains ASCII whitespace.
// Count complete segments during the parallel search. Defer only the gaps
// that touch a partition edge until the neighboring matches are known.
fn count_flash_parallel(
    artifact: &Artifact,
    text: &str,
    workers: usize,
    threshold: usize,
) -> usize {
    let step = text.len().div_ceil(workers * 4).max(64 * 1024);
    let count_gap = |gap: &str| {
        count_segment(
            artifact,
            gap,
            &mut None,
            &mut CacheStats::default(),
            Some(threshold),
        )
    };
    if !artifact.config.split_specials {
        return count_gap(text);
    }
    let cuts = flash_cuts(text, step, false);
    let parts: Vec<_> = cuts
        .par_windows(2)
        .map(|range| {
            let base = range[0];
            let part = &text[base..range[1]];
            let mut markers =
                dstok_core::special::deepseek_v41_added_spans(&artifact.vocab, part.as_bytes());
            let first = markers.next()?;
            let mut last = first.end;
            let mut count = 1;
            let mut local = None;
            let mut stats = CacheStats::default();
            for marker in markers {
                if last < marker.start {
                    count += count_segment(
                        artifact,
                        &part[last..marker.start],
                        &mut local,
                        &mut stats,
                        Some(threshold),
                    );
                }
                count += 1;
                last = marker.end;
            }
            Some((base + first.start, base + last, count))
        })
        .collect();

    // A gap may span multiple partitions with no markers. Always look it
    // up as one key, including the entire prompt when there are no matches.
    let mut gaps = Vec::with_capacity(parts.len() + 1);
    let mut previous = 0;
    let mut total = 0;
    for (first, last, count) in parts.into_iter().flatten() {
        if previous < first {
            gaps.push(&text[previous..first]);
        }
        total += count;
        previous = last;
    }
    if previous < text.len() {
        gaps.push(&text[previous..]);
    }
    total + gaps.into_par_iter().map(count_gap).sum::<usize>()
}

fn count_segment<'a>(
    artifact: &'a Artifact,
    segment: &'a str,
    local: &mut Option<FlashCounts<'a>>,
    stats: &mut CacheStats,
    split_threshold: Option<usize>,
) -> usize {
    get_or_compute_segment_count(
        artifact,
        segment.as_bytes(),
        split_threshold.is_some(),
        stats,
        |stats| {
            if let Some(threshold) = split_threshold.filter(|&n| segment.len() >= n) {
                return count_large_flash_text(artifact, segment, threshold);
            }
            count_text(artifact, segment, local, stats)
        },
    )
}

fn count_text<'a>(
    artifact: &'a Artifact,
    text: &'a str,
    local: &mut Option<FlashCounts<'a>>,
    stats: &mut CacheStats,
) -> usize {
    if use_flash_runs(artifact) {
        // Initialize only on a segment cache miss.
        let table = local.get_or_insert_with(|| FlashCounts::new(artifact));
        return table.count_text(text, stats);
    }
    if artifact.config.profile == TokenizerProfile::DeepSeekV41Flash {
        return count_spans(artifact, text, |bytes| {
            stats.misses += 1;
            crate::deepseek_v41::count_uncached(artifact, bytes)
        });
    }
    count_spans(artifact, text, |bytes| {
        get_or_compute(artifact, bytes, Some(stats)).len()
    })
}

pub(crate) fn count_spans<'a>(
    artifact: &Artifact,
    text: &'a str,
    mut run_len: impl FnMut(&'a [u8]) -> usize,
) -> usize {
    let mut total = 0;
    dstok_core::for_each_pretoken_span(artifact, text, |span| {
        total += run_len(&text.as_bytes()[span.start..span.end]);
    });
    total
}

// Only called inside the V4.1 worker pool, on a complete segment cache miss.
// Subranges never become segment cache keys or get truncated independently.
fn count_large_flash_text(artifact: &Artifact, text: &str, threshold: usize) -> usize {
    if text.len() >= threshold {
        if let Some((left, right)) = crate::deepseek_v41::split_near_middle(text) {
            let (a, b) = rayon::join(
                || count_large_flash_text(artifact, left, threshold),
                || count_large_flash_text(artifact, right, threshold),
            );
            return a + b;
        }
    }
    count_text(artifact, text, &mut None, &mut CacheStats::default())
}

// Retain only the most recently requested pool. Concurrent callers of the
// same size share workers. Calls already running can finish on the old pool
// if the size changes. Never hold the lock while tokenizing.
fn flash_pool(workers: usize) -> Arc<rayon::ThreadPool> {
    use std::sync::Mutex;
    static LAST: Mutex<Option<Arc<rayon::ThreadPool>>> = Mutex::new(None);
    let mut pool = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(current) = pool.as_ref() {
        if current.current_num_threads() == workers {
            return Arc::clone(current);
        }
    }
    let next = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("rayon pool"),
    );
    *pool = Some(Arc::clone(&next));
    next
}

fn flash_workers(bytes: usize, requested: usize) -> usize {
    let workers = requested.min(bytes / (8 * 1024));
    if workers <= 1 {
        return 1;
    }
    workers.min(std::thread::available_parallelism().map_or(1, usize::from))
}

fn count_flash_part<'a>(
    artifact: &'a Artifact,
    part: &'a str,
    local: &mut Option<FlashCounts<'a>>,
) -> usize {
    let mut stats = CacheStats::default();
    let mut previous = 0;
    let mut total = 0;
    if artifact.config.split_specials {
        for span in dstok_core::special::deepseek_v41_added_spans(&artifact.vocab, part.as_bytes())
        {
            if previous < span.start {
                total += count_text(artifact, &part[previous..span.start], local, &mut stats);
            }
            total += 1;
            previous = span.end;
        }
    }
    if previous < part.len() {
        total += count_text(artifact, &part[previous..], local, &mut stats);
    }
    total
}

/// Count one input without consulting or filling shared token caches.
/// V4.1 Flash can parallelize independent ranges. Other profiles use core.
pub fn count_once(artifact: &Artifact, text: &str, threads: usize) -> usize {
    if artifact.config.profile != TokenizerProfile::DeepSeekV41Flash {
        return dstok_core::count(artifact, text);
    }
    let workers = flash_workers(text.len(), threads);
    let reuse = use_flash_runs(artifact);
    let table = || reuse.then(|| FlashCounts::local_only(artifact));
    let total = if workers == 1 {
        count_flash_part(artifact, text, &mut table())
    } else {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let step = text.len().div_ceil(workers * 4).max(8 * 1024);
        let cuts = flash_cuts(text, step, true);
        // Workers take independent ranges on demand, retaining their own
        // local lookups between ranges only for the lifetime of this call.
        let next = AtomicUsize::new(0);
        flash_pool(workers).install(|| {
            (0..workers.min(cuts.len() - 1))
                .into_par_iter()
                .map(|_| {
                    let mut local = table();
                    let mut total = 0;
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i + 1 >= cuts.len() {
                            break;
                        }
                        total +=
                            count_flash_part(artifact, &text[cuts[i]..cuts[i + 1]], &mut local);
                    }
                    total
                })
                .sum()
        })
    };
    truncate_count(artifact, total)
}

pub fn count_parallel(artifact: &Artifact, text: &str, threads: usize) -> usize {
    if artifact.config.profile == TokenizerProfile::Qwen38_27B {
        return dstok_core::count(artifact, text);
    }
    if threads <= 1 {
        return count(artifact, text);
    }
    if artifact.config.profile == TokenizerProfile::DeepSeekV41Flash {
        // Reuse a worker's small lookup table across adjacent turns. No
        // per-pretoken work vector or synchronization is needed.
        let workers = flash_workers(text.len(), threads);
        if workers <= 1 {
            return count(artifact, text);
        }
        let threshold = 2 * (4 * 1024).max(text.len().div_ceil(workers * 4));
        let pool = flash_pool(workers);
        let total = pool.install(|| count_flash_parallel(artifact, text, workers, threshold));
        return truncate_count(artifact, total);
    }
    let pieces = dstok_core::plan_pieces(artifact, text);
    if pieces.len() <= 1 {
        return count(artifact, text);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");
    let count = pool.install(|| {
        pieces
            .par_iter()
            .map(|piece| match *piece {
                Piece::Added { .. } => 1,
                Piece::Pretoken { start, end } => {
                    get_or_compute(artifact, &text.as_bytes()[start..end], None).len()
                }
            })
            .sum()
    });
    truncate_count(artifact, count)
}

fn truncate(
    artifact: &Artifact,
    ids: &mut Vec<TokenId>,
    offsets: &mut SmallVec<[Offset; 64]>,
    specials: &mut Vec<bool>,
) {
    let max = match artifact.config.truncation {
        Truncation::None => return,
        Truncation::LongestFirst { max_length } | Truncation::OnlyFirst { max_length } => {
            max_length
        }
    };
    ids.truncate(max);
    offsets.truncate(max);
    specials.truncate(max);
}

fn truncate_count(artifact: &Artifact, count: usize) -> usize {
    match artifact.config.truncation {
        Truncation::None => count,
        Truncation::LongestFirst { max_length } | Truncation::OnlyFirst { max_length } => {
            count.min(max_length)
        }
    }
}

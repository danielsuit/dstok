# Correctness contract

## Reference

The production oracle is Hugging Face `tokenizers` 0.23.1 using the Oniguruma
backend and:

```text
encode(rendered_prompt, add_special_tokens=false)
```

Correctness means complete token-ID equality. Equal counts alone are
insufficient because two incorrect token streams can have the same length.

Each supported artifact is identified by the SHA-256 and structural facts in
its `fixtures/*/conformance.json`. Loading any modified or merely similar
tokenizer JSON fails.

## Shared implementation

ID, offset, and count APIs share:

- added-token extraction;
- exact pretoken boundaries;
- byte mapping;
- BPE merge ranks and `ignore_merges` behavior; and
- global truncation semantics.

Count-only operation changes the output sink, not tokenization decisions.

## Why cached counts remain exact

BPE is not additive across arbitrary boundaries. A cached prefix count plus a
suffix count is generally wrong.

HF extracts added tokens before pre-tokenization. For the pinned artifact,
ordinary text on each side of an extracted added token is processed
independently. The GLM loader also proves:

- no normalizer;
- no BPE dropout;
- no `lstrip`, `rstrip`, `single_word`, or normalized added tokens;
- `ByteLevel.add_prefix_space=false`; and
- no tokenizer-level padding or truncation.

The segment cache operates only after that exact extraction step. Its key
contains the artifact digest and complete segment bytes. Therefore:

- unchanged segments reuse the same deterministic count;
- changed segments cannot compare equal;
- a newly completed added token changes extraction and cannot reuse the old
  text segment; and
- hash collisions still require complete key equality.

Truncation is applied once after summing, never independently per segment.

Qwen3.8-27B applies NFC normalization after added-token extraction. It uses a
separate correctness-first core path (including HF-compatible normalization
alignment for offsets) and is not admitted to the raw segment-count cache.
DeepSeek V4 and V4.1 Flash use the same three sequential Split patterns
but have different added tokens. Each profile has its own matcher. The
V4.1 scanner groups numbers before applying text rules and preserves
end-of-piece whitespace behavior. Its output is checked against the V4
three-pass Oniguruma implementation. The scanner can separate ASCII
regions at a change in ASCII digit status or after an ASCII letter
before an ASCII nonletter. Both adjacent bytes must be ASCII. It adds
the original region offset to each span. Local lookup hits require full
byte and length equality, including when the key is packed into an integer.

The eight-byte letter and digit checks run only on verified ASCII ranges.
Each addition stays within one byte, so neighboring bytes cannot affect
the test. A little-endian load places the earliest input byte in the low
bits. Tests compare the result against a scalar scan for every ASCII byte
at each position, including the last partial block. The short ID lookup
stores the output index separately from the key and count. Seven input
bytes can produce at most seven byte-level IDs, which fit in the four
bits reserved for the count.

The V4.1 prefix filter skips impossible marker starts. The original
matcher selects the leftmost longest match. The scale suite checks
all 1,283 added tokens against this filter.
No added token in the pinned V4.1 vocabulary contains ASCII whitespace.
Parallel searches can therefore start at whitespace without losing a
match. The counter rejoins ordinary text before checking the segment cache.
For `count_once` and `encode_ids`, the cut must also follow an ASCII letter or digit.
Whitespace ends an ASCII letter run, and the first Split isolates the
preceding numeric run in the digit case. Both sides therefore retain the
same pretoken boundaries. Each one-off counting task claims a range by
incrementing a shared index. Every range is counted once. Only the sum
matters, so tasks can finish in any order. The counter skips shared cache
entries and applies truncation once to the sum. ID encoding
joins worker output in input order before truncation.
Within ASCII text, the first Split isolates groups of up to three digits.
The scale tests verify that each of the 1,110 possible groups produces
one token, including groups with leading zeros. A local lookup reuses
the count for intervening text only if all bytes match and the next byte
is a digit or the input range has ended.

The counter can reuse counts for complete ASCII ranges and repeated
blocks when every byte matches or both bytes at that position are ASCII
digits. This preserves digit positions, group lengths and all intervening
text. Repeated blocks start at a nonnumeric span and end after a complete
number. The counter checks that the next byte is a nondigit or the range
has ended. This reuse applies only to counts within a call. Shared caches
still compare the entire input byte for byte.

For short pretokens, the V4.1 count and ID paths merge the leftmost pair with the
lowest result ID. The loader checks that each result equals its rank
plus 259 and exceeds both input IDs. Every newly enabled merge therefore
has higher rank, so equal-rank occurrences still merge left to right.
Only pairs touching a merged token need new lookups. The reference
encoder in `dstok-core` independently uses the original BPE merge.

For the pinned V4.1 artifact, ranked BPE maps the decoded bytes of every
ordinary token back to that exact token. The exhaustive
`every_flash_single_token_shortcut_matches_ranked_bpe` test verifies this for
all 127,997 ordinary IDs and checks that the remaining IDs are added tokens.
This lets the V4.1 fast path resolve a short whole pretoken with a vocabulary
lookup even though the artifact sets `ignore_merges=false`. Missing words
still use ranked BPE. The shortcut is specific to this artifact.
The scale suite checks every indexed word against its original bytes,
all 65,536 byte pairs against the rank and result maps and all 127,741
merge rules against the pinned tokenizer.

## Required gates

Every release must pass:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo run -p xtask -- parity-glm52
cargo test -p dstok-oracle --test multi_profile_parity --test deepseek_v41_flash
```

The parity suite includes:

- frozen rendered gateway prompts;
- arbitrary Unicode;
- emoji, combining marks, CRLF, and trailing whitespace;
- overlapping and partially formed added tokens;
- append-only and edited histories with warm caches;
- scalar, ID-only, count-only, and parallel determinism; and
- a differential fuzz smoke test.

Longer fuzz runs use:

```sh
cargo run -p dstok-fuzz --features libfuzzer \
  --bin glm52-parity-fuzz -- -runs=10000
```

## Platform verification

The gates are architecture-sensitive in principle, so they are run on more than
the development host. No published crate contains architecture-gated code —
every `target_arch` and `target_feature` in the workspace lives in
`dstok-simd`, which is `publish = false` and absent from the `dstok` dependency
graph — but the C dependencies (`onig_sys`, `blake3`) and the parallel paths
still differ per platform.

| Platform | How | Scope |
|----------|-----|-------|
| macOS AArch64 | CI job + development host | full gates |
| Linux AArch64 | CI job + a 20-core bare-metal host | full gates, plus the 20M benchmark matrix |
| Linux x86_64 | CI job | full gates |

Cross-compiling from macOS to either Linux target does **not** work without a
cross C toolchain, because `onig_sys` and `blake3` build C. `cargo check
--target x86_64-apple-darwin` is a useful stand-in for catching x86-only
compile errors without leaving an Apple Silicon host, and it exercises
`dstok-simd`'s SSE4.2 and AVX2 paths.

## Changing the artifact or algorithm

Do not update an artifact digest merely to make a loader test pass. A tokenizer
change requires:

1. reviewing every configuration field that can affect IDs;
2. adding a new explicit profile or version;
3. regenerating frozen fixtures;
4. running differential tests against the exact upstream version;
5. publishing a new conformance manifest; and
6. rerunning large latency and RSS probes.

An optimized scanner must first prove exact span equality with Oniguruma and
then complete ID equality with HF before it can enter the production path.

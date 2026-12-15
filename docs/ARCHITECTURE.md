# Architecture

## Production data flow

The public `dstok::Tokenizer` owns an immutable, hash-verified `Artifact`.
Counting an already-rendered prompt follows this order:

1. Extract declared added tokens with HF-compatible leftmost-longest matching.
2. Split the remaining input into ordinary-text segments.
3. Look up each complete segment in the bounded exact count cache.
4. On a miss, split that segment according to the verified profile.
5. Check eligible pretokens in the profile's bounded caches.
6. Resolve misses using exact byte-level BPE or a verified single-token lookup.
7. Sum added-token and text-segment counts.
8. Apply tokenizer-level truncation once to the global result.

Full-ID encoding follows the same extraction, pre-tokenization, and BPE rules,
but does not use count-only segment entries because those intentionally omit
token IDs and offsets.

## Crate boundaries

### `dstok`

The supported public facade. It exposes verified loading, count-only encoding,
ID encoding, cache statistics, and explicit cache invalidation.

### `dstok-model`

Parses and validates tokenizer artifacts. The GLM-5.2 loader verifies the
artifact SHA-256 and rejects unsupported normalizers, pre-tokenizers, BPE
flags, post-processors, padding, truncation, vocabulary shapes, and added-token
flags.

### `dstok-core`

The safe scalar implementation. Added-token extraction, exact Oniguruma spans,
BPE merge behavior, IDs, offsets, and counts share this implementation.

### `dstok-fast`

Adds bounded process-wide caches and output-specialized sinks. DeepSeek
V4.1 Flash handles one- and two-byte pretokens directly. For three to
seven bytes the counter packs the full key, byte length and token count
into one 64-bit entry in a 2,048-slot table. A 256-slot table holds
longer keys with up to four probes and full byte comparisons. Counting
skips the shared pretoken cache through 32 bytes.

The Flash ID encoder uses the same packed keys for three- to seven-byte
pretokens, together with the start index in the worker's output vector.
Longer pretokens use a separate 256-slot table of borrowed keys and ID
ranges. A repeat copies IDs directly from the worker's output vector.
The default is up to eight workers, with a serial path on small inputs.
Worker buffers coexist with the final vector while it is assembled.
Full encodings with offsets continue to use the core BPE path.

V4.1 parallel counting divides the added-token search at ASCII whitespace.
Workers skip impossible marker prefixes before asking the added-token
matcher for the leftmost longest match. They count segments between
consecutive markers as they find them.
Text touching a partition edge waits until the nearest markers on both
sides are known. For segments of at least 512 KiB, workers hash
128 KiB blocks in parallel and combine the hashes in input order. Cache
hits still require equality of the entire input and artifact digest.

On a cache miss for a large segment,
workers can split it near the midpoint where the tokenizer always separates
the two sides. The supported cuts are ASCII digit to nondigit transitions
in either direction and ASCII letters followed by ASCII nonletters. Both
bytes must be ASCII. If no such boundary is nearby, one worker scans the
remaining text. The same boundaries let the ASCII scanner handle parts of
mixed-language inputs. Only the complete segment enters the shared cache.
Within each ASCII range, a local table holds up to 64 counts for spans
between numbers. It borrows the input and expires when the range is done.
The scanner checks eight bytes at a time when looking for the end of a
letter run or the next digit. It also skips blocks of eight spaces when
scanning indentation. Short tails still use byte-by-byte checks.
The counter can also reuse counts for repeated blocks up to 512 bytes
long and for the last ASCII range of at least 512 bytes. It compares
every byte and allows only digit values to change.

For `count_once` and `encode_ids`, V4.1 requires a stronger partition
boundary. ASCII whitespace must follow an ASCII letter or digit. The
one-off counter uses an atomic index to assign independent ranges.
Each task reuses its own lookup tables across the ranges it takes and
releases them before returning. Other profiles use the serial core
counter for `count_once`.

Loading V4.1 builds a 1 MiB index for decoded ordinary tokens between
2 and 32 bytes. A word lookup compares the original bytes after matching
the hash tag. The count and ID paths use a 256 KiB direct table for byte
pairs and a 2 MiB table for other merges. Each entry in the latter packs
both input IDs and the result ID into a single 64-bit word.

### Private development crates

`dstok-oracle`, `dstok-bench`, `dstok-fuzz`, `dstok-corpus`, `dstok-compat`,
`dstok-py`, and `dstok-simd` are not published. In particular, the public
package does not depend on the experimental SIMD pre-tokenizer.

## Ownership and concurrency

`Tokenizer` clones share an `Arc<Artifact>`. The artifact is immutable after
loading. Moka provides synchronized process-wide caches; values are pure
functions of the artifact digest and complete raw key bytes.

Parallel Flash calls share the most recently requested Rayon pool. A
different worker count replaces that pool. In-flight calls can finish
on the previous pool. The pool holds no prompt data between calls.

Cache capacities are process-wide, not per tokenizer, thread, tenant, or
request. Environment variables are read when each global cache is initialized,
so applications must set them before the first tokenizer call.

## Memory model

Count-only operation avoids materializing the complete ID, offset, and special
mask vectors. The segment cache retains raw prompt bytes by design to make
hash collisions incapable of changing a count. Its configured weight bounds
key and value payloads, but allocator and cache bookkeeping mean the setting is
not an exact RSS limit.

Large callers should additionally bound:

- concurrent request-body bytes;
- concurrent rendered-prompt bytes;
- CPU-bound tokenizer tasks; and
- request and tokenization deadlines.

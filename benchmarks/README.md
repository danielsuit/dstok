# Token counting benchmarks

## DeepSeek V4.1 Flash

### Eight-byte ASCII scans and short ID lookups

For five million tokens of Rust source, `count_once(text, 8)` took
17.39 ms and `encode_ids` took 18.05 ms. Both improved in all three
paired runs. Default Fastokens 0.3.7 produced the same IDs in
33.92–36.98 ms. At 32K the one-off count varied by run, and Fastokens
remained faster on very short inputs.

The scanner searches for the end of a letter run or the next digit
eight ASCII bytes at a time. The ID encoder now uses the counter's
packed keys for three- to seven-byte words and records each run's
position in the output. The ID tables use about 8 KiB more per active
task on 64-bit machines.

Times are in milliseconds on macOS arm64 with 11 logical CPUs. Each
dstok cell is the median of three nine-call medians, with up to eight
workers. The previous build ran first, second and then first. Both
tokenizers were loaded. The Fastokens column shows the range of two
nine-call medians of `len(tok.encode(text))`, including native ID
generation. Loading, file I/O and verification were outside the timer.

| Rust source tokens | Count before | Count after | Count time saved | IDs before | IDs after | Fastokens IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 | 0.175 | 0.168 | 4% | 0.240 | 0.184 | 0.143–0.264 |
| 64,000 | 0.273 | 0.248 | 9% | 0.357 | 0.322 | 0.224–0.351 |
| 1,000,000 | 4.448 | 3.624 | 19% | 5.128 | 4.043 | 7.585–8.613 |
| 5,000,000 | 20.474 | 17.387 | 15% | 23.782 | 18.054 | 33.919–36.983 |

The [paired results](deepseek-v41-ascii.json) include all 47 inputs,
the 13 dependency sizes in reverse build order and four confirmation
sizes. Every ID and count matched Fastokens. On the five-million-token
synthetic inputs, one-off counts took 0.544 ms for history and 0.704 ms
for plain code. Both repeat code with changing numbers. The real source
comparison uses the same input hashes as the earlier runs below.

### Earlier comparison with worker reuse

The one-off counter now lets each worker reuse short word counts while
processing several independent ranges. Each task releases its data when
the call ends. The ASCII scanner uses a byte classification table, and
the hot loop inlines the merge lookups. The short count table grew by
8 KiB per active counting task.

Times below are milliseconds on the same Rust dependency source, using a
loaded tokenizer on macOS arm64 with 11 logical CPUs. For dstok each cell
is the median of three nine-call medians. The previous build ran first,
then second, then first again. `count_once(text, 8)` and `encode_ids`
both use up to eight workers. The final column gives the range of two
nine-call medians of default Fastokens 0.3.7 `len(tok.encode(text))`,
which generates native token IDs. The third run only timed dstok.

| Tokens | Count before | Count after | Count time saved | IDs before | IDs after | Fastokens IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 | 0.200 | 0.167 | 17% | 0.290 | 0.242 | 0.122–0.175 |
| 64,000 | 0.449 | 0.336 | 25% | 0.456 | 0.407 | 0.221–0.253 |
| 1,000,000 | 5.778 | 4.469 | 23% | 8.193 | 5.480 | 6.999–7.842 |
| 5,000,000 | 23.706 | 21.403 | 10% | 28.501 | 27.869 | 35.813–40.943 |

The [paired results](deepseek-v41-worker-reuse.json) include all 47
inputs, the reverse-order run for 13 sizes of real source, and the four
confirmation sizes. The harness verified all counts and token IDs
against Fastokens. Background indexing was active, and the five-million
token comparison varied with run order. For synthetic five-million-token
inputs the single paired run took 0.904 to 0.567 ms on chat history and
0.964 to 1.054 ms on plain code.

### Earlier comparison after parallelizing ID encoding

The Flash `encode_ids` path now uses up to eight workers. On five
million tokens of Rust dependency source, it took 34.66 ms in the first
run and 29.75 ms with the build order reversed. The previous serial
path took 487.89 ms and 441.22 ms respectively. Default Fastokens
0.3.7 took 40.14 ms and 35.75 ms. Shorter inputs still often favor
Fastokens.

Each cell is a nine-call median in milliseconds on the same macOS arm64
machine with 11 logical CPUs. Both builds used `count_once(text, 8)` for
counts. The ID columns time native ID generation, including the final
buffer, using `encode_ids` and Python `len(tok.encode(text))`. All
tokenizers were loaded and worker pools were ready. Every ID and count
matched Fastokens on all 47 inputs. The second run repeated the 13
dependency sizes with the new build first. Background indexing was
active, so small timing differences are hard to interpret.

| Source | Tokens | Count before | Count after | IDs before | IDs after | Fastokens IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dependencies | 1,000 | 0.02121 | 0.01888 | 0.02804 | 0.01983 | 0.00863 |
| Dependencies | 16,000 | 0.161 | 0.147 | 0.420 | 0.199 | 0.127 |
| Dependencies | 64,000 | 0.484 | 0.679 | 2.068 | 0.856 | 0.241 |
| Dependencies | 100,000 | 0.746 | 0.685 | 8.505 | 1.002 | 0.864 |
| Dependencies | 256,000 | 1.751 | 1.592 | 22.081 | 1.648 | 2.072 |
| Dependencies | 1,000,000 | 6.111 | 7.475 | 95.165 | 6.205 | 8.063 |
| Dependencies | 5,000,000 | 33.606 | 29.479 | 487.892 | 34.660 | 40.140 |
| Repository | 70,013 | 0.814 | 0.733 | 9.876 | 0.936 | 1.052 |
| History | 5,000,000 | 0.860 | 0.697 | 97.009 | 12.467 | 58.049 |
| Plain code | 5,000,000 | 1.169 | 0.990 | 97.430 | 11.156 | 30.634 |
| Dependencies (reverse) | 1,000,000 | 5.347 | 6.664 | 88.019 | 8.547 | 7.868 |
| Dependencies (reverse) | 5,000,000 | 27.973 | 21.294 | 441.224 | 29.753 | 35.746 |

At five million tokens the new counter was faster on all three workloads.
On dependency source, counts at 32K, 64K and 1M took longer in both runs.
The synthetic history and plain code have far more repetition than the
real source files. The [paired measurements](deepseek-v41-parallel-ids.json)
include hashes, single-worker counts and all sizes. The fixtures match
the previous comparison below, including the 70,013-token snapshot of
this repository. Rebuilding the repository input after edits changes
that snapshot.

### Earlier comparison with serial ID encoding

On Rust dependency source, default Fastokens was faster through 100,000
tokens. The first measured size where `count_once(text, 8)` was faster
was 256,000 tokens. At five million tokens, it was 1.51× as fast. Repeated
synthetic history and plain code benefit much more from count reuse
within a single input.

Each value is the median of nine calls in milliseconds on macOS arm64
with 11 logical CPUs. Fastokens 0.3.7 uses Python `len(tok.encode(text))`
with defaults and builds a native encoding. The Rust counter returns just
the length, skips shared token caches, and uses up to eight workers.
Small inputs use fewer workers. Both tokenizers were loaded and worker
pools were ready. File I/O and verification are excluded.

| Tokens | Rust source (Fastokens) | Rust source (dstok) | History (Fastokens) | History (dstok) | Plain (Fastokens) | Plain (dstok) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.00171 | 0.00400 | 0.00263 | 0.00367 | 0.00187 | 0.00304 |
| 512 | 0.00483 | 0.0126 | 0.00600 | 0.00387 | 0.00500 | 0.00313 |
| 1,000 | 0.00858 | 0.0213 | 0.00983 | 0.00425 | 0.00883 | 0.00396 |
| 4,000 | 0.0323 | 0.0676 | 0.0345 | 0.00608 | 0.0329 | 0.00579 |
| 16,000 | 0.124 | 0.155 | 0.150 | 0.0247 | 0.129 | 0.0224 |
| 32,000 | 0.127 | 0.235 | 0.273 | 0.0309 | 0.103 | 0.0315 |
| 64,000 | 0.194 | 0.388 | 0.537 | 0.0510 | 0.203 | 0.0464 |
| 100,000 | 0.533 | 0.589 | 0.937 | 0.0548 | 0.420 | 0.0520 |
| 256,000 | 1.494 | 1.359 | 2.609 | 0.105 | 1.114 | 0.0906 |
| 500,000 | 3.490 | 2.396 | 5.331 | 0.130 | 2.233 | 0.186 |
| 1,000,000 | 8.319 | 5.398 | 10.334 | 0.178 | 4.482 | 0.242 |
| 2,500,000 | 18.203 | 12.862 | 26.788 | 0.359 | 13.286 | 0.409 |
| 5,000,000 | 37.318 | 24.716 | 54.343 | 0.613 | 23.544 | 0.703 |

In this earlier run Fastokens produced **all token IDs** faster on
all 47 inputs. Both libraries produced identical IDs. This comparison
uses the same Fastokens timing and dstok's serial `encode_ids` path.
Each library creates a native ID buffer and returns its length to the
benchmark. Neither copies individual IDs into Python during timing.

| Input | Tokens | Fastokens encode (ms) | dstok encode_ids (ms) | dstok count_once (ms) |
| --- | ---: | ---: | ---: | ---: |
| This repository | 70,013 | 0.582 | 8.137 | 0.619 |
| Rust dependencies | 5,000,000 | 37.318 | 446.450 | 24.716 |
| Synthetic history | 5,000,000 | 54.343 | 95.114 | 0.613 |
| Synthetic plain code | 5,000,000 | 23.544 | 95.432 | 0.703 |

The [raw results](deepseek-v41-fastokens.json) include input hashes,
one-, four- and eight-worker timings, first-call latency and cache results.
The Rust dependency input spans 1,779 source files from 82 crates up to
the five-million-token cut. The two synthetic inputs repeat Rust
functions and test output with changing numbers, with chat markers in
the history only.

<details>
<summary>Reproduce the size comparison</summary>

Run from the repository root in Bash or Zsh. The dependency input uses
the crates listed in the report from the local Cargo registry. Run
`cargo fetch --locked` if needed.

```bash
work=$(mktemp -d)
python3 -m venv "$work/env"
"$work/env/bin/pip" install fastokens==0.3.7
sizes=(128 512 1000 4000 16000 32000 64000 100000 256000 500000 1000000 2500000 5000000)
"$work/env/bin/python" - "$work/deps.rs" <<'PYTHON'
import json, os, sys
from pathlib import Path
home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
root = next((home / "registry/src").glob("index.crates.io-*"))
crates = json.loads(Path("benchmarks/deepseek-v41-fastokens.json").read_text())["dependency_crates"]
files = sorted(f for name in crates for f in (root / name / "src").rglob("*.rs")
               if f.stat().st_size <= 128 * 1024)
with Path(sys.argv[1]).open("wb") as out:
    for f in files:
        if out.tell():
            out.write(b"\n")
        out.write(f.read_bytes())
        if out.tell() >= 22 * 1024**2:
            break
PYTHON
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/deps" --input "$work/deps.rs" --targets "${sizes[@]}"
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/history" --targets "${sizes[@]}"
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/plain" --plain --targets "${sizes[@]}"
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/repo" --input dstok-*/src/*.rs \
  --targets 128 512 1000 4000 16000 32000 64000 70013
for input in deps history plain repo; do
  cargo run --release --locked -p dstok-bench --example flash_scale -- "$work/$input"
done
```

</details>

### Previous build comparison through five million tokens

For five million tokens, `count_once(text, 8)` took 0.72 ms on both
synthetic workloads. The previous build took 1.35 ms for the coding history
and 1.05 ms for the plain code. Both workloads repeat Rust source and test
output with changing numbers. On a less repetitive input of 70,013 tokens
from this repository, the median fell from 0.72 to 0.65 ms. That input
uses the UTF-8 files in `dstok-*/src/*.rs` sorted by path and joined with
one newline.

`count_once` skips shared token caches. `count_parallel` retains complete
segments for repeated calls and growing histories. With empty caches,
`count_parallel` improved from 2.90 to 2.36 ms on the five-million-token
history and slowed from 3.45 to 3.80 ms on plain code. With warm caches,
it improved from 1.80 to 1.65 ms on the history and 1.26 to 1.19 ms on
plain code.

Times are in milliseconds on macOS arm64 with 11 logical CPUs. Both
builds requested eight workers. The first one-off call includes worker
setup and is a single observation. Other columns show medians of nine
runs with the worker pool ready. The cached columns show the current
build with shared caches cleared before each sample (cold) or with
identical input repeated (warm). The table excludes tokenizer loading,
file I/O and verification.

| Input | Tokens | Previous one-off | New one-off | First one-off | Cached cold | Cached warm | Fastokens encode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| History | 100,000 | 0.070 | 0.058 | 0.254 | 0.132 | 0.073 | 0.964 |
| History | 1,000,000 | 0.325 | 0.187 | 0.370 | 0.574 | 0.338 | 10.345 |
| History | 2,500,000 | 0.681 | 0.360 | 0.555 | 1.398 | 0.837 | 25.796 |
| History | 5,000,000 | 1.353 | 0.721 | 0.842 | 2.363 | 1.651 | 54.795 |
| Plain code | 100,000 | 0.074 | 0.080 | 0.335 | 0.262 | 0.108 | 0.402 |
| Plain code | 1,000,000 | 0.283 | 0.195 | 0.435 | 0.712 | 0.247 | 4.111 |
| Plain code | 2,500,000 | 0.564 | 0.423 | 0.679 | 1.494 | 0.627 | 11.963 |
| Plain code | 5,000,000 | 1.047 | 0.722 | 0.936 | 3.796 | 1.193 | 23.461 |
| Repository | 70,013 | 0.721 | 0.651 | 0.851 | 0.767 | 0.091 | 0.677 |

Fastokens 0.3.7 loads the [pinned DeepSeek tokenizer](../fixtures/deepseek-v4.1-flash/SOURCE.md)
and generates the reference IDs. The Rust harness verifies every ID before
timing and checks every count. The last column measures Python
`len(tok.encode(text, add_special_tokens=False))` with Fastokens defaults.
This produces an encoding. The dstok columns measure count-only calls
that skip the output ID vector.

See the [previous build](deepseek-v41-scale-previous.json) and the current
[history](deepseek-v41-scale.json), [plain code](deepseek-v41-scale-plain.json)
and [repository](deepseek-v41-scale-repo.json) results, including the
one-worker and four-worker runs. In separate processes that loaded the
tokenizer and counted the five-million-token history once, peak RSS was
[80.9 MiB for count_once](deepseek-v41-5m-once-rss.json) and
[96.1 MiB for count_parallel](deepseek-v41-5m-rss.json). The elapsed times
in the memory reports include tokenizer loading.

Run from the repository root. The temporary directory holds the Python
environment, input text and reference IDs. Fastokens is only needed to
generate the benchmark data.

```sh
work=$(mktemp -d)
python3 -m venv "$work/env"
"$work/env/bin/pip" install fastokens==0.3.7
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/history"
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/plain" --plain
"$work/env/bin/python" dstok-bench/flash_scale.py "$work/repo" --input dstok-*/src/*.rs
for input in history plain repo; do
  cargo run --release --locked -p dstok-bench --example flash_scale -- "$work/$input"
done
for probe in dstok-once dstok; do
  cargo run --release --locked -p dstok-bench -- --profile deepseek-v4.1-flash \
    --input "$work/history/5000000.txt" --probe "$probe" --threads 8
done
```

### Earlier single-thread measurements

Median single-thread latency on Apple Silicon, macOS arm64, Rust 1.85.0,
with default cache budgets. Each run verifies every token ID against
Hugging Face `tokenizers` 0.23.1 before timing. Tokenizer loading and file I/O
are excluded. Cold samples clear both caches before each call. Warm samples
reuse complete segment counts.

The previous build already streamed V4.1 pretoken spans. The current build
keeps lengths for short pretokens, verifies single-token matches against
the pinned vocabulary and probes up to four slots for repeated words.

| Input | Tokens | Samples | Previous cold | Current cold | Speedup | Current warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One turn | 241 | 51 | 0.156 ms | 21.58 µs | 7.2× | 1.96 µs |
| Rust source | 8,508 | 21 | 1.914 ms | 0.996 ms | 1.9× | 14.21 µs |
| 128 turns | 113,871 | 7 | 3.287 ms | 1.931 ms | 1.7× | 0.336 ms |

The synthetic histories repeat ASCII code and test output. The source case
uses the actual Rust loader file. Unicode-heavy text and different repetition
patterns can give different results.

| Raw data | Original three-pass | Previous streaming | Current |
| --- | --- | --- | --- |
| One turn | [Reference](deepseek-v41-short-reference.json) | [Previous](deepseek-v41-short-streaming.json) | [Current](deepseek-v41-short-fast.json) |
| Rust source | — | [Previous](deepseek-v41-source-streaming.json) | [Current](deepseek-v41-source-fast.json) |
| 128 turns | [Reference](deepseek-v41-long-reference.json) | [Previous](deepseek-v41-long-streaming.json) | [Current](deepseek-v41-long-fast.json) |

Reproduce the current build with these commands. With `--input`, the file
supplies the entire prompt, so the report uses zero for `requested_tokens`.

```sh
cargo run --release -p dstok-bench -- --profile deepseek-v4.1-flash \
  --targets 128 --turns 1 --iterations 51 --threads 1
cargo run --release -p dstok-bench -- --profile deepseek-v4.1-flash \
  --input dstok-model/src/loader.rs --iterations 21 --threads 1
cargo run --release -p dstok-bench -- --profile deepseek-v4.1-flash \
  --targets 100000 --turns 128 --iterations 7 --threads 1
```

## GLM-5.2 on Apple Silicon

Measured on Apple Silicon (`aarch64-apple-darwin`, 11 logical CPUs) with the
pinned GLM-5.2 artifact and HF `tokenizers` 0.22.2. Every workload passed full
token-ID equality before timing.

These artifacts were recorded before the reference implementation was moved to
`tokenizers` 0.23.1, and their `hf-0.22.2` labels are kept as the record of
what was actually measured. Token IDs are identical under both versions, so
the comparison remains meaningful, but a re-run is needed before any of these
timings are attributed to 0.23.1.

The full run used one timed sample per size, so these are latency observations,
not statistically stable p95/p99 claims:

- 1.50M actual tokens: HF 1.049 s; dstok cold count 0.437 s and exact
  segment-warm count 5.69 ms.
- 4.98M actual tokens: HF 3.329 s; dstok cold count 1.334 s and exact
  segment-warm count 17.86 ms.
- 9.95M actual tokens: HF 6.754 s; dstok cold count 2.772 s and exact
  segment-warm count 37.70 ms.
- 19.89M actual tokens: HF 15.558 s; dstok cold count 5.191 s and exact
  segment-warm count 70.26 ms.
- 19.89M append-only full recounts at 25/50/75/100%, starting cold: HF
  37.094 s; dstok 5.717 s (6.49×).

An isolated 19.89M-token process measured:

- HF `encode_fast`: 16.276 s and 8.640 GB peak RSS.
- dstok first count with 64 MiB pretoken and 128 MiB segment budgets:
  5.970 s and 0.294 GB peak RSS.
- dstok first count with both caches disabled: 11.516 s and 0.231 GB peak RSS.

The count-only segment cache reduced a repeated exact 19.89M-token count from
the previous 4.925 s pretoken-cache path to 70.26 ms. The append-only sequence
fell from the previous 12.905 s to 5.717 s because each newly added quarter is
tokenized once while unchanged added-token-delimited text segments are reused.
Keys contain complete raw bytes plus the artifact digest, so hash collisions
cannot change results.

The first unseen 19.89M-token prompt still requires a full scan and took
5.191 s. Full-ID encoding also cannot use a count-only segment cache. The
existing 2/4/8-worker path remains slower and bypasses segment-count reuse, so
the serial `count` API remains the recommended gateway path.

## GLM-5.2 on Linux AArch64

`glm52-full-linux-aarch64.json` repeats the same matrix on a 20-core bare-metal
`aarch64-unknown-linux-gnu` host with Rust 1.85.0. Unlike the Apple Silicon
artifacts, this run was recorded against the current `tokenizers` 0.23.1 pin,
and every workload passed full token-ID equality before timing.

| Tokens | HF `encode_fast` | dstok cold | dstok segment-warm | Append-only: HF vs dstok |
|--------|------------------|------------|--------------------|--------------------------|
| 1.50M  | 1.004 s | 0.417 s | 5.21 ms | 3.101 s vs 0.445 s (6.97×) |
| 4.98M  | 4.175 s | 1.468 s | 17.56 ms | 10.362 s vs 1.494 s (6.93×) |
| 9.95M  | 8.182 s | 2.863 s | 34.63 ms | 20.230 s vs 2.937 s (6.89×) |
| 19.89M | 16.547 s | 5.748 s | 69.68 ms | 41.107 s vs 5.871 s (7.00×) |

The host was shared and under concurrent load during the run, so these are
conservative rather than best-case timings. The relative shape matches the
Apple Silicon matrix closely — segment-warm counts land within a few percent at
every size — which is the property worth checking across platforms. Absolute
times are not comparable between the two hosts.

Correctness gates (`cargo test --workspace --all-targets`, Clippy with
warnings denied, and `xtask parity-glm52`) also pass on this host and on Linux
x86_64 in CI. See `docs/CORRECTNESS.md` for the platform matrix.

Artifacts:

- `glm52-full.json`: full 1.5M/5M/10M/20M matrix.
- `glm52-full-linux-aarch64.json`: the same matrix on Linux AArch64, recorded
  against `tokenizers` 0.23.1.
- `glm52-quick.json`: five-sample 100K-token smoke benchmark.
- `glm52-rss-hf.json`: isolated HF 20M probe.
- `glm52-rss-dstok.json`: isolated bounded-cache dstok 20M probe.
- `glm52-rss-dstok-cache-off.json`: isolated cache-off dstok 20M probe.

The per-row `peak_rss_bytes` in `glm52-full.json` is the high-water mark of the
entire mixed process and must not be used for implementation-level RSS
comparison. Use the isolated RSS probe files for that comparison.

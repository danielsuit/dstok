"""Generate exact-size Flash text and ID fixtures for the local scale benchmark."""
import argparse
from array import array
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns

from fastokens import Tokenizer


def history(target):
    # Vary file names and numbers across turns, leaving ordinary text long enough
    # to measure scanning, BPE, and repeated-token lookups within a turn.
    blocks = ["<｜begin▁of▁sentence｜><｜System｜>Review the changes and run tests."]
    for turn in range(target // 3000 + 1):
        blocks.append(
            f"<｜User｜>Review module {turn}.<｜Assistant｜>Reading source.\n"
            f"<｜tool▁output▁begin｜>src/parser_{turn}.rs\n"
        )
        for line in range(100):
            blocks.append(
                f"pub fn parse_{turn}_{line}(input: &str) -> Result<Node, ParseError> "
                "{ /* preserve offsets and diagnostics */ todo!() }\n"
                f"test parser::case_{turn}_{line} ... ok\n"
            )
        blocks.append("<｜tool▁output▁end｜><｜Assistant｜>Tests passed.<｜end▁of▁sentence｜>")
    return "".join(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plain", action="store_true", help="remove chat markers")
    mode.add_argument("--input", nargs="+", type=Path, help="join UTF-8 files in path order")
    parser.add_argument("--targets", nargs="+", type=int, help="exact token prefix lengths")
    args = parser.parse_args()
    if args.targets and min(args.targets) < 1:
        parser.error("token targets must be positive")
    args.directory.mkdir(parents=True, exist_ok=True)
    model = Path(__file__).resolve().parents[1] / "fixtures/deepseek-v4.1-flash/tokenizer.json"
    tok = Tokenizer.from_file(str(model))
    if args.input:
        corpus = "\n".join(path.read_bytes().decode() for path in sorted(args.input))
        workload = "files"
    else:
        targets = args.targets or [100000, 1000000, 2500000, 5000000]
        corpus = history(max(targets))
        workload = "plain" if args.plain else "history"
        if args.plain:
            corpus = re.sub(r"<｜[^｜]*｜>", "\n", corpus)
    tokens = tok.encode(corpus, add_special_tokens=False).ids
    if args.input:
        targets = args.targets or [len(tokens)]
        if max(targets) > len(tokens):
            parser.error(f"input only has {len(tokens):,} tokens")
    report = {
        "version": version("fastokens"),
        "workload": workload,
        "iterations": 9,
        "rows": [],
    }
    for n in targets:
        text = corpus if n == len(tokens) else tok.decode(tokens[:n], skip_special_tokens=False)
        if not corpus.startswith(text):
            raise ValueError(f"token {n:,} does not end on a lossless text boundary")
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) != n:
            raise ValueError(f"requested {n}, got {len(ids)}")
        raw = array("I", ids)
        if raw.itemsize != 4:
            raise ValueError("expected 32-bit unsigned integers")
        if sys.byteorder != "little":
            raw.byteswap()
        data = text.encode()
        (args.directory / f"{n}.txt").write_bytes(data)
        (args.directory / f"{n}.ids").write_bytes(raw.tobytes())
        # Fastokens produces a complete encoding. Avoid copying IDs to Python
        # in timed samples, as an application needing only the length would.
        samples = []
        for _ in range(report["iterations"]):
            start = perf_counter_ns()
            size = len(tok.encode(text, add_special_tokens=False))
            samples.append((perf_counter_ns() - start) / 1e6)
            assert size == n
        report["rows"].append(
            {
                "tokens": n,
                "bytes": len(data),
                "sha256": sha256(data).hexdigest(),
                "encode_p50_ms": median(samples),
            }
        )
        print(f"{n:,} tokens, {len(data):,} UTF-8 bytes", flush=True)
    (args.directory / "fastokens.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Codec design space for short token-ID values (PVLDB paper, Section 4).

For every WildChat test message (the same 114,842 values as compress_by_length.py), stored on its
own with pgtoken's 5-byte-or-longer value header, how many bytes does each way of writing its o200k
IDs take?

  raw24         3 bytes per ID (pgtoken's raw codec for o200k)
  leb128 IDs    one LEB128 varint per raw ID, no renumbering
  freq          one LEB128 varint per frequency rank (pgtoken's freq codec, without the lz4 stage)
  svb ranks     Stream VByte over the same ranks: 2 control bits per value plus 1-4 data bytes
  ans           an order-0 rANS coder (constriction, 32-bit words) with a static model of the
                training frequencies, the same information freq's ranking holds
  entropy       the order-0 bound of that model: sum of -log2 p(id), rounded up to whole bytes.
                No static order-0 coder (Huffman, ANS, arithmetic) can beat it on a value.
  pgtoken       freq, or freq_lz4 when lz4 makes it smaller (what pgtoken stores)

The model and the ranking come from the training half (22.6M tokens). Unseen IDs: freq maps them
past the table (rank k + id), the model gives them add-0.5 smoothing.

Also times decode to a uint32 ID array for pgtoken and ans on a share of the values (single
thread, best of 3, one Python call per value for both, so both carry the same call overhead).

Output: <run>/codec_space.json and a markdown table on stdout. Prints progress every 20,000
values. Usage:
    uv run --with constriction --with lz4 python paper/codec_space.py --out paper/runs/<run>
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import numpy as np
import pgtoken_rs as R
import tiktoken

from compress_by_length import rank_table

BUCKETS = [(1, 15), (16, 31), (32, 63), (64, 127), (128, 255), (256, 511), (512, 1023), (1024, 2047), (2048, 1 << 30)]


def leb_len(x: np.ndarray) -> np.ndarray:
    """Bytes of an unsigned LEB128 varint for each element."""
    x = x.astype(np.int64)
    n = np.ones_like(x)
    for k in (7, 14, 21, 28):
        n += x >= (1 << k)
    return n


def header_len(n: int) -> int:
    return 4 + int(leb_len(np.array([n]))[0])


def svb_len(r: np.ndarray) -> int:
    data = 1 + (r >= 1 << 8).astype(np.int64) + (r >= 1 << 16) + (r >= 1 << 24)
    return int(data.sum()) + (len(r) + 3) // 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="~/.cache/pgtoken/compress_length/wildchat_40000.json.gz")
    ap.add_argument("--time-frac", type=float, default=0.2)
    ap.add_argument("--max", type=int, default=0, help="smoke: only the first N test values")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--example", default="okay so I have some files that I am doing cat",
                    help="report every method's bytes for the test message that starts with this "
                         "(the paper's running example)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import constriction

    os.makedirs(args.out, exist_ok=True)
    with gzip.open(os.path.expanduser(args.cache), "rt", encoding="utf-8") as f:
        d = json.load(f)
    enc = tiktoken.get_encoding("o200k_base")
    vocab = enc.n_vocab
    train = [np.asarray(x, dtype=np.uint32) for x in enc.encode_ordinary_batch(d["train"], num_threads=4)]
    test_text = [m["text"] for m in d["test"]][: args.max or None]
    test = [np.asarray(x, dtype=np.uint32) for x in enc.encode_ordinary_batch(test_text, num_threads=4)]
    print(f"{len(train)} train values ({sum(map(len, train))} tokens), {len(test)} test values", flush=True)

    table, rank_of, _ = rank_table(train, vocab)
    counts = np.bincount(np.concatenate(train).astype(np.int64), minlength=vocab)[:vocab].astype(np.float64)
    p = (counts + 0.5) / (counts + 0.5).sum()
    bits = -np.log2(p)
    model = constriction.stream.model.Categorical(p.astype(np.float32), perfect=False)

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for i, ids in enumerate(test):
        n = len(ids)
        if n == 0:
            continue
        h = header_len(n)
        ranks = rank_of[ids]
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(ids.astype(np.int32), model)
        words = coder.get_compressed()
        pg = R.encode(ids, "freq", 1, table)
        row = {"n": n, "utf8": len(test_text[i].encode("utf-8", "surrogatepass")),
               "raw24": h + 3 * n, "leb128_ids": h + int(leb_len(ids).sum()),
               "freq": h + int(leb_len(ranks).sum()), "svb_ranks": h + svb_len(ranks),
               "ans": h + 4 * len(words), "entropy": h + int(np.ceil(bits[ids].sum() / 8)),
               "pgtoken": len(pg)}
        if rng.random() < args.time_frac:
            def best(fn):
                b = 1 << 62
                for _ in range(3):
                    a = time.perf_counter_ns()
                    fn()
                    b = min(b, time.perf_counter_ns() - a)
                return b
            row["ns_pgtoken"] = best(lambda: np.frombuffer(R.decode(pg, table), "<u4"))
            row["ns_ans"] = best(lambda: constriction.stream.stack.AnsCoder(words).decode(model, n))
            assert np.array_equal(constriction.stream.stack.AnsCoder(words).decode(model, n), ids.astype(np.int32))
        if test_text[i].startswith(args.example):
            row["example"] = True
        rows.append(row)
        if (i + 1) % 20000 == 0:
            print(f"  {i + 1} values, {time.time() - t0:.0f} s", flush=True)

    methods = ["raw24", "leb128_ids", "freq", "svb_ranks", "ans", "entropy", "pgtoken"]
    summary = {}
    for lo, hi in BUCKETS + [(1, 1 << 30)]:
        g = [r for r in rows if lo <= r["n"] <= hi]
        key = "all" if (lo, hi) == (1, 1 << 30) else (f"{lo}+" if hi > 1 << 20 else f"{lo}-{hi}")
        s = {"values": len(g)}
        for m in methods:
            s[m] = float(np.median([r["utf8"] / r[m] for r in g]))
            s[m + "_bytes_per_token"] = float(sum(r[m] for r in g) / sum(r["n"] for r in g))
        s["ans_smaller_than_freq"] = float(np.mean([r["ans"] < r["freq"] for r in g]))
        s["ans_smaller_than_pgtoken"] = float(np.mean([r["ans"] < r["pgtoken"] for r in g]))
        for m in ("pgtoken", "ans"):
            ts = [r["ns_" + m] / r["n"] for r in g if "ns_" + m in r]
            s["ns_per_token_" + m] = float(np.median(ts)) if ts else None
        summary[key] = s

    print("\n| tokens | values | " + " | ".join(methods) + " | ns/tok pgtoken | ns/tok ans |")
    print("|---" * (len(methods) + 4) + "|")
    for k, s in summary.items():
        print(f"| {k} | {s['values']} | " + " | ".join(f"{s[m]:.2f}" for m in methods)
              + f" | {s['ns_per_token_pgtoken'] or 0:.0f} | {s['ns_per_token_ans'] or 0:.0f} |")
    ex = next(r for r in rows if r.get("example"))
    print("\nexample value:", json.dumps(ex))
    with open(os.path.join(args.out, "codec_space.json"), "w") as f:
        json.dump({"config": vars(args), "summary": summary, "example": ex,
                   "train_tokens": int(counts.sum()), "table_k": int((counts > 0).sum())}, f, indent=1)
    print(f"wrote {args.out}/codec_space.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

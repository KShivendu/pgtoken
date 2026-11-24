#!/usr/bin/env python3
"""Equality, DISTINCT, GROUP BY and hash joins: text columns vs tokens columns.

A compressed text value has to be decompressed before PostgreSQL can compare or hash it.
A tokens value is compared and hashed as stored bytes, with no decode, which is only correct
because one vocabulary has exactly one encoding of a given id sequence. This measures what
that buys today, and so what a design with several encodings per vocabulary would give up.

Data: 20000 rows drawn with replacement from the 2931 distinct 512-token prose test chunks,
so each value repeats ~7 times. Stored four ways: text (pglz), text (lz4), tokens raw, tokens
freq. Runs in its own database (pgtoken_eq) with vocabulary ids 100 and 101, so it never
collides with the other benchmarks' vocabularies or ranking files.

--source wildchat (PVLDB paper): real ChatGPT messages instead. Every message of the test half of
the WildChat sample cached by paper/compress_by_length.py (allenai/WildChat-1M, ODC-BY), each
stored once, no resampling, so duplicates are the natural ones ("hi", "continue", repeated
prompts). o200k ids (tiktoken), raw24 for the raw arm, freq trained on the train half. Also
reports the real stored size per arm (table, TOAST, average pg_column_size), which checks the
offline ratios of compress_by_length.py inside PostgreSQL.

Usage:
    uv run python benchmarks/bench_equality.py
    PGTOKEN_DSN=postgresql://postgres:postgres@127.0.0.1:5455/postgres \
        uv run python benchmarks/bench_equality.py --source wildchat --out paper/runs/<run>/equality.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import psycopg
import pgtoken_rs as R
import tiktoken

import pgcommon as C
import tnbench as T

DB = "pgtoken_eq"
TABLES = {
    "text (pglz)": ("eq_text", "text"),
    "text (lz4)": ("eq_lz4", "text COMPRESSION lz4"),
    "tokens raw": ("eq_raw", "pgtoken.eq_raw"),
    "tokens freq": ("eq_freq", "pgtoken.eq_freq"),
}
QUERIES = {
    # count(DISTINCT body) is not here: an aggregate's DISTINCT always sorts, and tokens has no
    # ordering, so it errors. SELECT DISTINCT can hash instead, which is what this times.
    "SELECT DISTINCT body (hash)": ("SELECT count(*) FROM (SELECT DISTINCT body FROM {t}) s", False),
    "GROUP BY body (hash aggregate)": ("SELECT count(*) FROM (SELECT body FROM {t} GROUP BY body) s", False),
    "self join a.body = b.body (hash join)": ("SELECT count(*) FROM {t} a JOIN {t} b ON a.body = b.body", False),
    "WHERE body = <one value> (scan)": ("SELECT count(*) FROM {t} WHERE body = (SELECT body FROM {t} WHERE id = 7)", True),
}


def db_conn() -> psycopg.Connection:
    dsn = os.environ.get("PGTOKEN_DSN")
    if dsn:
        return psycopg.connect(dsn, dbname=DB, autocommit=True)
    env = C.pg_env()
    return psycopg.connect(host=env["PGHOST"], port=int(env["PGPORT"]), user="postgres", dbname=DB, autocommit=True)


def load_wildchat(path: str) -> tuple[list[str], list[str]]:
    import gzip
    with gzip.open(os.path.expanduser(path), "rt", encoding="utf-8") as f:
        d = json.load(f)
    ok = lambda t: t and "\x00" not in t  # a text column cannot hold NUL
    return [t for t in d["train"] if ok(t)], [m["text"] for m in d["test"] if ok(m["text"])]


def setup_wildchat(path: str, max_rows: int) -> dict:
    enc = tiktoken.get_encoding("o200k_base")
    train, test = load_wildchat(path)
    test = test[:max_rows] if max_rows else test
    print(f"wildchat: {len(test)} test messages ({len(set(test))} distinct), {len(train)} train messages", flush=True)
    ids = [np.asarray(enc.encode(t, disallowed_special=()), dtype=np.uint32) for t in test]
    return setup_values("pgtoken_eq_wc", "wc", ("eq_wc_raw", 102), ("eq_wc_freq", 103), test, ids,
                        [enc.encode(t, disallowed_special=()) for t in train])


def setup_code(piece: int, rows: int, seed: int) -> dict:
    """codeparrot Python (token-storage code_test.npy, r50k ids) decoded to text and re-encoded as
    o200k, cut into pieces of exactly `piece` tokens. Rows are drawn with replacement, so every
    piece repeats a few times and the join and DISTINCT compare equal values, not just hash them.
    The freq ranking is trained on code_train. Long code is where freq_lz4 is written, so this is
    the case where equality and hashing must decompress first (Section 3.4 of the paper)."""
    r50k, enc = tiktoken.get_encoding("r50k_base"), tiktoken.get_encoding("o200k_base")
    stream = enc.encode_ordinary(r50k.decode(T.load_ids("code_test")[:3_000_000].tolist()))
    pieces = []
    for s in range(0, len(stream) - piece, piece):
        p = stream[s:s + piece]
        try:
            txt = enc.decode_bytes(p).decode("utf-8")
        except UnicodeDecodeError:
            continue
        if "\x00" not in txt:
            pieces.append((txt, np.asarray(p, dtype=np.uint32)))
    pick = np.random.default_rng(seed).integers(0, len(pieces), rows)
    print(f"code: {rows} rows drawn from {len(pieces)} pieces of {piece} tokens, "
          f"{len(set(pick.tolist()))} distinct", flush=True)
    tr = enc.encode_ordinary(r50k.decode(T.load_ids("code_train")[:4_000_000].tolist()))
    return setup_values("pgtoken_eq_code", "cd", ("eq_cd_raw", 104), ("eq_cd_freq", 105),
                        [pieces[i][0] for i in pick], [pieces[i][1] for i in pick],
                        [tr[i:i + 4096] for i in range(0, len(tr), 4096)])


def setup_values(db: str, prefix: str, raw_vocab: tuple, freq_vocab: tuple, test: list[str],
                 ids: list[np.ndarray], train_ids: list[list[int]]) -> dict:
    """Load the same values into four tables (text pglz, text lz4, tokens raw24, tokens freq) and
    report what each stores. Both token vocabularies get o200k's id-to-bytes mapping, so
    body::text works (for LIKE)."""
    global DB
    DB = db
    with C.connect() as admin:
        if not admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB,)).fetchone():
            admin.execute(f"CREATE DATABASE {DB}")
    conn = db_conn()
    conn.execute("CREATE EXTENSION IF NOT EXISTS pgtoken")
    enc = tiktoken.get_encoding("o200k_base")
    nv = enc.n_vocab
    raw = C.raw_codec_for(nv)
    (raw_name, raw_id), (freq_name, freq_id) = raw_vocab, freq_vocab
    for name, kind, vid in ((raw_name, "raw", raw_id), (freq_name, "freq", freq_id)):
        if not conn.execute("SELECT 1 FROM pgtoken.vocabulary WHERE name = %s", (name,)).fetchone():
            conn.execute("SELECT pgtoken.create_vocabulary(%s, %s, compression => %s, id => %s)", (name, nv, kind, vid))
    if conn.execute("SELECT ranked FROM pgtoken.vocabulary_info(%s)", (freq_name,)).fetchone()[0] is None:
        conn.execute("CREATE TEMP TABLE tr(ids int[])")
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO tr VALUES (%s)", [(x,) for x in train_ids])
        conn.execute(f"SELECT pgtoken.train('{freq_name}', 'SELECT ids FROM tr')")
    load_o200k_mapping(conn, enc, (raw_name, freq_name))
    tbl = R.Table.from_bytes(C.ranking_bytes(conn, freq_name))
    tables = {"text (pglz)": (f"{prefix}_text", "text"), "text (lz4)": (f"{prefix}_lz4", "text COMPRESSION lz4"),
              "tokens raw24": (f"{prefix}_raw", f"pgtoken.{raw_name}"), "tokens freq": (f"{prefix}_freq", f"pgtoken.{freq_name}")}
    storage, n_lz4 = {}, 0
    for label, (t, col) in tables.items():
        conn.execute(f"DROP TABLE IF EXISTS {t}")
        conn.execute(f"CREATE TABLE {t} (id int PRIMARY KEY, body {col})")
        is_text = col.startswith("text")
        with conn.cursor() as cur, cur.copy(f"COPY {t} (id, body) FROM STDIN (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "text" if is_text else "bytea"])
            for rid, (txt, x) in enumerate(zip(test, ids)):
                if is_text:
                    v = txt
                elif t.endswith("_raw"):
                    v = R.encode(x, raw, raw_id)
                else:
                    v = R.encode(x, "freq", freq_id, tbl)
                    n_lz4 += v[0] == 0x14  # tag = (version 1 << 4) | codec 4 (freq_lz4)
                cp.write_row((rid, v))
        conn.execute(f"VACUUM ANALYZE {t}")
        row = conn.execute(
            f"SELECT pg_total_relation_size('{t}'), pg_relation_size('{t}'),"
            f" coalesce(pg_total_relation_size(nullif(reltoastrelid, 0)), 0),"
            f" pg_indexes_size('{t}'), (SELECT avg(pg_column_size(body)) FROM {t}),"
            f" (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY pg_column_size(body)) FROM {t})"
            f" FROM pg_class WHERE oid = '{t}'::regclass").fetchone()
        storage[label] = {"total_bytes": row[0], "heap_bytes": row[1], "toast_bytes": row[2],
                          "index_bytes": row[3], "avg_value_bytes": float(row[4]), "p50_value_bytes": float(row[5])}
        print(f"  loaded {label:<13} {t}: total {row[0] / 1e6:.1f} MB (heap {row[1] / 1e6:.1f}, TOAST "
              f"{row[2] / 1e6:.1f}, pkey {row[3] / 1e6:.1f}), value avg {row[4]:.0f} B, p50 {row[5]:.0f} B", flush=True)
    print(f"  freq values written as freq_lz4: {n_lz4} of {len(test)} ({100 * n_lz4 / len(test):.1f}%)", flush=True)
    utf8 = [len(t.encode()) for t in test]
    storage["utf8"] = {"avg_value_bytes": float(np.mean(utf8)), "p50_value_bytes": float(np.median(utf8)),
                       "total_bytes": int(np.sum(utf8)), "tokens_total": int(sum(len(x) for x in ids))}
    storage["freq_lz4_values"] = int(n_lz4)
    for k in (0, len(test) // 2):  # two concrete rows, as stored
        print(f"  example row {k}: {len(ids[k])} tokens, {utf8[k]} B UTF-8: {test[k][:100]!r}", flush=True)
    conn.close()
    return {"tables": tables, "storage": storage, "rows": len(test), "distinct": len(set(test))}


def load_o200k_mapping(conn: psycopg.Connection, enc, vocabs: tuple[str, ...]) -> None:
    """Give each vocabulary o200k's id-to-bytes table (write-once), so body::text decodes."""
    todo = [v for v in vocabs
            if conn.execute("SELECT mapped FROM pgtoken.vocabulary_info(%s)", (v,)).fetchone()[0] is None]
    if not todo:
        return
    conn.execute("CREATE TEMP TABLE mp(id int, bytes bytea)")
    with conn.cursor() as cur, cur.copy("COPY mp (id, bytes) FROM STDIN (FORMAT BINARY)") as cp:
        cp.set_types(["int4", "bytea"])
        for i in range(enc.n_vocab):
            try:
                cp.write_row((i, enc.decode_single_token_bytes(i)))
            except KeyError:  # o200k has unassigned ids just below its special tokens
                continue
    for v in todo:
        conn.execute(f"SELECT pgtoken.load_mapping('{v}', 'SELECT id, bytes FROM mp')")
    conn.execute("DROP TABLE mp")


def setup(rows: int, seed: int) -> None:
    with C.connect() as admin:
        if not admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB,)).fetchone():
            admin.execute(f"CREATE DATABASE {DB}")
    env = C.pg_env()
    conn = psycopg.connect(host=env["PGHOST"], port=int(env["PGPORT"]), user="postgres", dbname=DB, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS pgtoken")
    for name, kind, vid in (("eq_raw", "raw", 100), ("eq_freq", "freq", 101)):
        if not conn.execute("SELECT 1 FROM pgtoken.vocabulary WHERE name = %s", (name,)).fetchone():
            conn.execute("SELECT pgtoken.create_vocabulary(%s, 50257, compression => %s, id => %s)", (name, kind, vid))
    if conn.execute("SELECT ranked FROM pgtoken.vocabulary_info('eq_freq')").fetchone()[0] is None:
        train = T.load_ids("prose_train")[:2_000_000]
        conn.execute("CREATE TEMP TABLE tr(ids int[])")
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO tr VALUES (%s)", [(train[i:i + 4096].tolist(),) for i in range(0, len(train), 4096)])
        conn.execute("SELECT pgtoken.train('eq_freq', 'SELECT ids FROM tr')")
    tbl = R.Table.from_bytes(C.ranking_bytes(conn, "eq_freq"))

    enc = tiktoken.get_encoding("r50k_base")  # the corpus is stored as r50k (= gpt2) ids
    test = T.load_ids("prose_test")
    chunks = [test[i * 512:(i + 1) * 512].astype(np.uint32) for i in range(len(test) // 512)]
    # A text column cannot hold a NUL byte, and one chunk has one (token 188, "\x00"). A tokens
    # column stores it fine, but every arm must hold the same data, so drop it everywhere.
    nul = [i for i, c in enumerate(chunks) if "\x00" in enc.decode(c.tolist())]
    chunks = [c for i, c in enumerate(chunks) if i not in nul]
    print(f"dropped {len(nul)} chunk(s) a text column cannot store (NUL byte): {nul}", flush=True)
    pick = np.random.default_rng(seed).integers(0, len(chunks), rows)
    texts = {i: enc.decode(chunks[i].tolist()) for i in set(pick.tolist())}
    print(f"{rows} rows from {len(chunks)} chunks, {len(set(pick.tolist()))} distinct values", flush=True)

    for label, (t, col) in TABLES.items():
        conn.execute(f"DROP TABLE IF EXISTS {t}")
        conn.execute(f"CREATE TABLE {t} (id int PRIMARY KEY, body {col})")
        with conn.cursor() as cur, cur.copy(f"COPY {t} (id, body) FROM STDIN (FORMAT BINARY)") as cp:
            is_text = col.startswith("text")
            cp.set_types(["int4", "text" if is_text else "bytea"])
            for rid, c in enumerate(pick.tolist()):
                if is_text:
                    v = texts[c]
                elif t == "eq_raw":
                    v = R.encode(chunks[c], "raw16", 100)
                else:
                    v = R.encode(chunks[c], "freq", 101, tbl)
                cp.write_row((rid, v))
        conn.execute(f"VACUUM ANALYZE {t}")
        mb = conn.execute(f"SELECT pg_total_relation_size('{t}') / 1e6").fetchone()[0]
        print(f"  loaded {label:<12} {t}: {mb:.1f} MB", flush=True)
    conn.close()


def timed(conn: psycopg.Connection, q: str, reps: int) -> tuple[float, object, str]:
    ts, out = [], None
    for _ in range(reps):
        a = time.perf_counter()
        out = conn.execute(q).fetchone()[0]
        ts.append((time.perf_counter() - a) * 1e3)
    plan = " ".join(r[0] for r in conn.execute("EXPLAIN " + q).fetchall())
    node = next((n for n in ("Index Scan", "Bitmap Heap Scan", "HashAggregate", "Hash Join", "Sort", "Seq Scan")
                 if n in plan), "?")
    return float(np.median(ts)), out, node


def extra_queries(conn: psycopg.Connection, tables: dict, args, n_rows: int) -> dict:
    """Operations that need characters, plus two lookups that explain the scan lookup's cost.

    - LIKE and decode-to-text: a tokens column has no characters, so both run on body::text,
      which decodes every row through the vocabulary's mapping.
    - The same scan lookup on body::bytea (tokens only): byteaeq stops at a size mismatch, like
      texteq, so the gap between it and `=` is what `=` spends on rows whose sizes differ.
    - 1,000 lookups by content through a hash index on body, as a nested loop. Every arm returns
      the same count."""
    step = max(1, n_rows // 1000)
    like = args.like.replace("'", "''")
    # pgtoken ships no tokens -> bytea cast. A binary-coercible one is safe for this diagnostic:
    # it relabels the stored bytes, and every vocabulary type is a domain over pgtoken.tokens.
    conn.execute("DO $c$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_cast WHERE castsource = 'pgtoken.tokens'::regtype"
                 " AND casttarget = 'bytea'::regtype) THEN CREATE CAST (pgtoken.tokens AS bytea) WITHOUT FUNCTION;"
                 " END IF; END $c$")
    qs = {
        f"WHERE body LIKE '%{args.like}%' (scan)": lambda t, tok: (
            f"SELECT count(*) FROM {t} WHERE {'body::text' if tok else 'body'} LIKE '%{like}%'"),
        "sum(length(body as text)) (decode every row)": lambda t, tok: (
            f"SELECT sum(length({'body::text' if tok else 'body'})) FROM {t}"),
        "WHERE body::bytea = <one value> (scan, bytes only)": lambda t, tok: (
            f"SELECT count(*) FROM {t} WHERE body::pgtoken.tokens::bytea"
            f" = (SELECT body::pgtoken.tokens::bytea FROM {t} WHERE id = 7)"
            if tok else None),
    }
    res = {}
    conn.execute("SET enable_sort = off")
    for qname, mk in qs.items():
        res[qname], line = {}, []
        for label, (t, col) in tables.items():
            q = mk(t, not col.startswith("text"))
            if q is None:
                continue
            ms, out, node = timed(conn, q, args.reps)
            res[qname][label] = {"ms_p50": ms, "result": out, "plan_node": node}
            line.append(f"{label} {ms:7.1f} ms")
        outs = {v["result"] for v in res[qname].values()}
        print(f"{qname:<45} " + " | ".join(line) + ("" if len(outs) == 1 else f"   RESULTS DIFFER {outs}"), flush=True)

    qname = f"{len(range(0, n_rows, step))} lookups of body = <value> (hash index)"
    res[qname], line = {}, []
    for label, (t, _) in tables.items():
        a = time.perf_counter()
        conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_body_hash ON {t} USING hash (body)")
        build_s = time.perf_counter() - a
        conn.execute(f"VACUUM ANALYZE {t}")
        isz = conn.execute(f"SELECT pg_relation_size('{t}_body_hash')").fetchone()[0]
        for k in ("hashjoin", "mergejoin", "seqscan", "material"):
            conn.execute(f"SET enable_{k} = off")
        q = (f"SELECT count(*) FROM generate_series(0, {n_rows - 1}, {step}) g JOIN {t} q ON q.id = g"
             f" JOIN {t} x ON x.body = q.body")
        ms, out, node = timed(conn, q, args.reps)
        for k in ("hashjoin", "mergejoin", "seqscan", "material"):
            conn.execute(f"RESET enable_{k}")
        res[qname][label] = {"ms_p50": ms, "result": out, "plan_node": node,
                             "index_bytes": isz, "index_build_s": build_s}
        line.append(f"{label} {ms:7.1f} ms ({node}, index {isz / 1e6:.1f} MB)")
    outs = {v["result"] for v in res[qname].values()}
    print(f"{qname:<45} " + " | ".join(line) + ("" if len(outs) == 1 else f"   RESULTS DIFFER {outs}"), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--source", choices=["prose", "wildchat", "code"], default="prose")
    ap.add_argument("--piece", type=int, default=2048, help="--source code: tokens per value")
    ap.add_argument("--extra", action="store_true",
                    help="also time LIKE, decode-to-text, a bytes-only scan and hash-index lookups")
    ap.add_argument("--like", default="python", help="--extra: the LIKE '%%<this>%%' substring")
    ap.add_argument("--wildchat-cache", default="~/.cache/pgtoken/compress_length/wildchat_40000.json.gz")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "equality_results.json"))
    args = ap.parse_args()
    tables, extra = TABLES, {}
    if args.source == "wildchat":
        extra = setup_wildchat(args.wildchat_cache, args.max_rows)
        tables = extra.pop("tables")
    elif args.source == "code":
        extra = setup_code(args.piece, args.rows, args.seed)
        tables = extra.pop("tables")
    else:
        setup(args.rows, args.seed)

    conn = db_conn()
    conn.execute("SET search_path = public, pgtoken")  # a bare = on tokens needs pgtoken on the path
    conn.execute("SET max_parallel_workers_per_gather = 0")
    conn.execute("SET work_mem = '256MB'")
    for t, _ in tables.values():  # warm shared buffers so this times compare and hash, not disk
        conn.execute(f"SELECT count(*) FROM {t} WHERE body IS NOT NULL")

    res = {}
    for qname, (q, sort_ok) in QUERIES.items():
        conn.execute(f"SET enable_sort = {'on' if sort_ok else 'off'}")
        res[qname] = {}
        line = []
        for label, (t, _) in tables.items():
            ts, out = [], None
            for _ in range(args.reps):
                a = time.perf_counter()
                out = conn.execute(q.format(t=t)).fetchone()[0]
                ts.append((time.perf_counter() - a) * 1e3)
            plan = " ".join(r[0] for r in conn.execute("EXPLAIN " + q.format(t=t)).fetchall())
            node = next((n for n in ("HashAggregate", "Hash Join", "Sort", "Seq Scan") if n in plan), "?")
            res[qname][label] = {"ms_p50": float(np.median(ts)), "result": out, "plan_node": node}
            line.append(f"{label} {np.median(ts):7.1f} ms")
        results = {v["result"] for v in res[qname].values()}
        print(f"{qname:<40} " + " | ".join(line) + ("" if len(results) == 1 else f"   RESULTS DIFFER {results}"), flush=True)

    if args.extra:
        res.update(extra_queries(conn, tables, args, extra["rows"]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "results": res, **extra}, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

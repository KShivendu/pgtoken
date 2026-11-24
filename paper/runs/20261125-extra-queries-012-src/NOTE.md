# Pre-release runs of pgtoken 0.1.2 (built from source)

Three rounds of `benchmarks/bench_equality.py --extra`. Each measured a build of branch
`eq-toast-cache` made with `paper/docker/Dockerfile.server-src`, before the release. The paper uses
the run on the released 0.1.2 package (`20261125-extra-queries-012`), not these.

| round | folder | build | what happened |
|---|---|---|---|
| 1 | `-src`  | first version, never committed on its own: 33b0f86 without the input check, the cache skip and the one-header shortcut | WildChat lookup: raw24 15.5 ms, freq 20.4 ms. Code freq lookup 75.2 ms. WildChat self join 3-6% slower than 0.1.1. `wildchat.log` was overwritten by round 2, so only `wildchat.json` is left. |
| 2 | `-src2` | 33b0f86 | WildChat raw24 lookup regressed to 37.0 ms: the looked-up TOAST value was never cached. Stopped after WildChat (`code.partial.log`). |
| 3 | `-src3` | 749722d | Fixes round 2: raw24 17.8 ms, freq 20.7 ms; code freq 75.4 ms. The code hash-index step died when the host disk filled up (PostgreSQL PANIC: no space left on device), so `code.json` was never written. |

The equal-size fast path (4d7097a) was not measured before the release.

#!/bin/bash
# pgtoken 0.1.2 release .deb (paper/docker/Dockerfile.server), same settings as extra-queries-011.
cd ~/pgtoken-cl/pgtoken
export TOKEN_STORAGE_REPO=$HOME/pgtoken-cl/token-storage PYTHONUNBUFFERED=1 PGTOKEN_DSN="host=127.0.0.1 port=5457 user=postgres password=postgres dbname=postgres"
for s in wildchat code; do ~/pgtoken-cl/.venv/bin/python benchmarks/bench_equality.py --source $s --extra --out paper/runs/20261125-extra-queries-012/$s.json > paper/runs/20261125-extra-queries-012/$s.log 2>&1; done
echo ALL_DONE >> paper/runs/20261125-extra-queries-012/code.log

# Benchmarks

Online compression benchmarks for phitoken models on a prefix of enwik9.

```
python -m benchmarks fetch                 # download enwik9.zip (322 MB) to ~/.cache/phitoken, check hashes
python -m benchmarks list [-v]             # configs and their spec hashes (-v prints the full specs)
python -m benchmarks run interp-o4 [...]   # run configs (or "all"), -j N to run in parallel
python -m benchmarks baselines             # gzip, bzip2, xz and zstd on the same data
python -m benchmarks compare [labels]      # table of the latest run of each label
```

Defaults: bytes `[0, 8MiB)` of enwik9, results recorded every 64KiB. Change
with `--offset`, `--length`, `--chunk` (sizes like `1MiB`, `256KiB`, `1e6`).

## Protocol

Each byte is predicted from all the bytes before it, then learned. Its cost is
`-log2 p`, and the total is the size an arithmetic coder driven by the model
would compress the data to. `compare` shows the cumulative bits/byte at
power-of-two checkpoints, which is the learning curve.

A run is rejected and not recorded if

- the model's distribution over all 256 byte values doesn't sum to 1
  (checked every 4096 bytes, `--check-every`), or
- the probability `process` gives a byte differs from the one in that
  distribution, i.e. the model learned the byte before predicting it.

## Records

One JSON line per run in `results/<dataset>.jsonl`, committed to the repo:

- `model.spec`: the full spec the model was built from, with every default
  filled in (classes, nested components, arguments), and its `spec_hash`.
  Configs live in `configs.py`. Labels are just names, the spec is what
  identifies the model.
- `code`: the commit, and whether the code had uncommitted changes.
- `bench`: dataset, slice, the slice's sha256 (pinned in `checksums.json`).
- `summary`, `checkpoints`, `chunks` (per-64KiB bits, node counts, seconds),
  `checks`, `env`.

Runs of uncommitted code go to `results/local/` (git ignored) instead, so
every committed record can be reproduced from its commit. Compressor runs
don't depend on the code and always go to the committed file. A re-run of an
unchanged spec at a new commit should give exactly the same bits; `compare`
flags it if it doesn't.

With `run --cache-log-probs`, each byte's cost (`-log2 p`, float32, so
32MiB for an 8MiB run) is saved outside the repo in
`~/.cache/phitoken/runs/<run_id>.npy`, for looking at where two models
differ byte by byte. Off by default. Set `PHITOKEN_DATA` to move the cache.

## Adding models

Anything with `process(seq) -> probabilities`, `next_distribution(symbols)`
and `stats() -> dict` can be benchmarked; give it a spec in `configs.py`.
Arguments which can't be written as JSON (lambdas, arbitrary objects) can't
be part of a spec, so the record can always rebuild the model.

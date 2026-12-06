# Benchmarks

Online compression benchmarks for phitoken models on a prefix of enwik9.

```
python -m benchmarks fetch                 # download enwik9.zip (322 MB) to ~/.cache/phitoken, check hashes
python -m benchmarks list [-v]             # configs and their spec hashes (-v prints the full specs)
python -m benchmarks run interp-o4 [...]   # run configs (or "all"), -j N to run in parallel
python -m benchmarks baselines             # gzip, bzip2, xz and zstd on the same data
python -m benchmarks compare [labels]      # table of the latest run of each label
python -m benchmarks run X --train-length 8MiB      # train-test protocol, see below
python -m benchmarks compare --train-length 8MiB    # table of train-test runs
python -m benchmarks tune X --train-length 8MiB --grid 'discount=[0.3,0.45]' --grid 'concentration=[8,16]'
```

Defaults: bytes `[0, 8MiB)` of enwik9, results recorded every 64KiB. Change
with `--offset`, `--length`, `--chunk` (sizes like `1MiB`, `256KiB`, `1e6`).

## Protocol

Each byte is predicted from all the bytes before it, then learned. Its cost is
`-log2 p`, and the total is the size an arithmetic coder driven by the model
would compress the data to. `compare` shows the cumulative bits/byte at
power-of-two checkpoints, which is the learning curve.

The `±1σ` column is a rough uncertainty of the full-length bits/byte: the
standard deviation of the bits/byte of the 64KiB chunks divided by the square
root of the number of chunks. Bytes are strongly correlated with their
neighbours, so per-byte statistics would understate it badly; chunks are
nearly independent of each other. It is a measure of how much the score
depends on the particular text, not run-to-run noise (runs are
deterministic). Differences between configs much smaller than it may not
hold on other data.

There is far more data than we benchmark on, and models get better the more
they see, so speed trades off directly against bits/byte. The `@600s` column
is a rough estimate of the cumulative bits/byte a model would reach in a
fixed time instead of on a fixed amount of data, assuming its speed stays
the same and its cumulative bits/byte keeps dropping by the same amount for
every doubling of the data:

    bits/byte + slope*log2(seconds/time_budget)

`slope` is the run's own drop over its last doubling of the data (the
`drop/2x` column), clipped to between 0 and `--speed-penalty` (default 0.075
bits/byte), so models which have stopped learning, like the compressors with
their fixed windows, get little credit for being fast. The time budget
(`--time-budget`, default 600 seconds) is the time the estimate is for.
Timings depend on what else was running, so treat small differences in this
column with suspicion.
`compare --sort speed-adjusted` orders the table by it.

A run is rejected and not recorded if

- the model's distribution over all 256 byte values doesn't sum to 1
  (checked every 4096 bytes, `--check-every`), or
- the probability `process` gives a byte differs from the one in that
  distribution, i.e. the model learned the byte before predicting it.

## Train-test protocol

With `--train-length`, a model is trained once on
`[--train-offset, +train-length)` and then predicts every byte of a separate
test slice (by default the 1MiB right after the training data, set with
`--offset` and `--length`) from the bytes of the test slice before it,
without learning anything. It measures how well a fixed model generalizes,
and only the test slice is predicted, which makes it much faster for models
whose predictions are expensive. Its bits/byte are not comparable with
online ones, so `compare` shows the two protocols separately.

A model needs `train(seq)`, `calc_probs(seq)`, `distribution(seq, end,
symbols)` and `stats()` (see `models.py`). Besides the normalization check,
the probabilities of `calc_probs` must match `distribution`, and predicting
the start of the test slice again at the end must give the same
probabilities, i.e. nothing was learned from it. The training and test
slices must not overlap. The `batch-*` configs (a `MarkovModel` with a
subsequence sampler) only run with this protocol.

## Tuning estimator parameters

Training doesn't depend on the estimator's parameters, so `tune` trains a
config once (train-test) and then scores every point of a grid of estimator
arguments on the same tree, each with a new estimator built from the
config's estimator spec with the point's arguments. Values are JSON lists,
so per-depth values work too (`'discount=[[0.6,0.4,0.3],0.3]'`), and `-j N`
scores points in parallel (forked workers share the trained tree). Configs
in which something used in training refers to the estimator, such as the
entropy pruner, are refused. Each point is recorded with the spec it
corresponds to, the same bits a train-test run of that spec from scratch
gives, in `results/local/<dataset>-tuning.jsonl` (with a `tuning` field and
the shared training time). Grids produce many records, so they are never
committed, and `compare` doesn't read them.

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
every committed record can be reproduced from its commit. The results and
`checksums.json` (where the hash of each new slice is pinned the first time
it is loaded) don't count as code changes. Compressor runs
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

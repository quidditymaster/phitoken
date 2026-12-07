"""Scoring of models and the run records, with one of two protocols.

online-per-byte  every byte is predicted from everything before it and then
                 learned, and costs -log2 of the probability the model gave
                 it. The total is the size an arithmetic coder driven by the
                 model would compress the data to.
train-test       the model is trained once on a training slice, then every
                 byte of a separate test slice is predicted from the bytes
                 of the test slice before it, without learning anything.
                 Scores how well a fixed model generalizes, and only the
                 test slice needs predicting.

Two checks guard every run, and a run which fails either is not recorded:

  normalization  every check_every bytes the model's distribution over all
                 256 byte values must sum to 1.
  consistency    the probability given to each checked byte must equal the
                 one in that distribution: online, process predicts before
                 it learns, train-test, predicting the start of the test
                 slice again at the end gives the same probabilities, i.e.
                 nothing was learned from it.
"""
import datetime
import json
import math
import pathlib
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from . import data as bench_data
from .spec import build, resolve, spec_hash

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"
PROTOCOL = "online-per-byte"
TRAIN_TEST = "train-test"
PROTOCOLS = (PROTOCOL, TRAIN_TEST)
NORMALIZATION_TOLERANCE = 1e-9


class BenchmarkError(RuntimeError):
    pass


def parse_size(text):
    """'8MiB' -> 8388608, also KiB, GiB, plain ints and scientific notation (1e6)."""
    if isinstance(text, int):
        return text
    text = text.strip()
    units = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "K": 10**3, "M": 10**6, "G": 10**9}
    for unit, factor in units.items():
        if text.endswith(unit):
            return int(float(text[:-len(unit)])*factor)
    return int(float(text))


def format_size(n):
    for unit, factor in [("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)]:
        if n >= factor and n % factor == 0:
            return "{}{}".format(n//factor, unit)
    return str(n)


def checkpoints(length, first=2**16):
    """Powers of two from first up to length, and length itself."""
    points = []
    point = first
    while point < length:
        points.append(point)
        point *= 2
    points.append(length)
    return points


#################
# scoring


def score_model(model, data, chunk_size=2**16, check_every=4096, progress=None):
    """Run a model over data online. Returns (per_byte_bits, chunk_stats,
    check_stats). progress, if given, is called with
    (bytes_done, cumulative_bits, stats) after every chunk."""
    n = len(data)
    per_byte = np.empty(n, dtype=np.float64)
    chunk_stats = {"bits": [], "nodes": [], "seconds": []}
    check_positions = list(range(check_every//2, n, check_every)) if check_every else []
    check_iter = iter(check_positions)
    next_check = next(check_iter, None)
    max_norm_error = 0.0
    max_consistency_error = 0.0
    total_bits = 0.0
    start_time = time.perf_counter()

    def process(start, end):
        if end <= start:
            return
        probs = np.asarray(model.process(data[start:end]), dtype=np.float64)
        if len(probs) != end - start:
            raise BenchmarkError("process returned {} probabilities for {} bytes".format(len(probs), end - start))
        if not np.all((probs > 0) & (probs <= 1 + NORMALIZATION_TOLERANCE)):
            bad = int(np.flatnonzero(~((probs > 0) & (probs <= 1 + NORMALIZATION_TOLERANCE)))[0])
            raise BenchmarkError("probability {!r} at byte {}".format(probs[bad], start + bad))
        per_byte[start:end] = -np.log2(probs)

    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(n, chunk_start + chunk_size)
        chunk_time = time.perf_counter()
        position = chunk_start
        while next_check is not None and next_check < chunk_end:
            process(position, next_check)
            distribution = model.next_distribution(range(256))
            max_norm_error = max(max_norm_error, abs(math.fsum(distribution) - 1.0))
            expected = distribution[data[next_check]]
            process(next_check, next_check + 1)
            got = 2.0**-per_byte[next_check]
            max_consistency_error = max(max_consistency_error, abs(got - expected)/expected)
            position = next_check + 1
            next_check = next(check_iter, None)
        process(position, chunk_end)
        chunk_bits = math.fsum(per_byte[chunk_start:chunk_end])
        total_bits += chunk_bits
        stats = model.stats()
        chunk_stats["bits"].append(round(chunk_bits, 3))
        chunk_stats["nodes"].append(stats.get("nodes"))
        chunk_stats["seconds"].append(round(time.perf_counter() - chunk_time, 4))
        if progress is not None:
            progress(chunk_end, total_bits, stats)

    if max_norm_error > NORMALIZATION_TOLERANCE:
        raise BenchmarkError("distribution sums are off by up to {:.3g}".format(max_norm_error))
    if max_consistency_error > 1e-9:
        raise BenchmarkError(
            "process disagrees with next_distribution by up to {:.3g} (relative)".format(max_consistency_error)
        )
    check_stats = {
        "every": check_every,
        "n": len(check_positions),
        "max_norm_error": max_norm_error,
        "max_consistency_error": max_consistency_error,
        "seconds_total": time.perf_counter() - start_time,
    }
    return per_byte, chunk_stats, check_stats


REQUIRED_METHODS = {
    PROTOCOL: ("process", "next_distribution", "stats"),
    TRAIN_TEST: ("train", "calc_probs", "distribution", "stats"),
}


def check_interface(model, protocol):
    missing = [name for name in REQUIRED_METHODS[protocol] if not hasattr(model, name)]
    if missing:
        raise BenchmarkError("{} has no {} method(s), needed for the {} protocol".format(
            type(model).__name__, ", ".join(missing), protocol))


def score_train_test(model, train, test, chunk_size=2**16, check_every=4096, log=None):
    """Train model on train, then score every byte of test without learning.
    Returns (per_byte_bits, chunk_stats, check_stats, timings)."""
    start_time = time.perf_counter()
    model.train(train)
    train_seconds = time.perf_counter() - start_time
    if log is not None:
        log(train_seconds)
    per_byte, chunk_stats, check_stats, test_seconds = score_test(model, test, chunk_size, check_every)
    timings = {"train_seconds": train_seconds, "test_seconds": test_seconds}
    return per_byte, chunk_stats, check_stats, timings


def score_test(model, test, chunk_size=2**16, check_every=4096):
    """Score every byte of test with a trained model, without learning.
    Returns (per_byte_bits, chunk_stats, check_stats, test_seconds)."""
    test_time = time.perf_counter()
    probs = np.asarray(model.calc_probs(test), dtype=np.float64)
    test_seconds = time.perf_counter() - test_time
    n = len(test)
    if len(probs) != n:
        raise BenchmarkError("calc_probs returned {} probabilities for {} bytes".format(len(probs), n))
    ok = (probs > 0) & (probs <= 1 + NORMALIZATION_TOLERANCE)
    if not np.all(ok):
        bad = int(np.flatnonzero(~ok)[0])
        raise BenchmarkError("probability {!r} at byte {}".format(probs[bad], bad))
    per_byte = -np.log2(probs)

    check_positions = list(range(check_every//2, n, check_every)) if check_every else []
    max_norm_error = 0.0
    max_consistency_error = 0.0
    for position in check_positions:
        distribution = model.distribution(test, position, range(256))
        max_norm_error = max(max_norm_error, abs(math.fsum(distribution) - 1.0))
        expected = distribution[test[position]]
        max_consistency_error = max(max_consistency_error, abs(probs[position] - expected)/expected)
    #nothing was learned from the test slice
    again = np.asarray(model.calc_probs(test[:min(n, chunk_size)]), dtype=np.float64)
    max_consistency_error = max(
        max_consistency_error, float(np.max(np.abs(again - probs[:len(again)])/probs[:len(again)], initial=0.0))
    )
    if max_norm_error > NORMALIZATION_TOLERANCE:
        raise BenchmarkError("distribution sums are off by up to {:.3g}".format(max_norm_error))
    if max_consistency_error > 1e-9:
        raise BenchmarkError(
            "calc_probs disagrees with distribution, or with itself after scoring the test slice,"
            " by up to {:.3g} (relative)".format(max_consistency_error)
        )

    nodes = model.stats().get("nodes")
    chunk_stats = {"bits": [], "nodes": []}
    for chunk_start in range(0, n, chunk_size):
        chunk_stats["bits"].append(round(math.fsum(per_byte[chunk_start:chunk_start + chunk_size]), 3))
        chunk_stats["nodes"].append(nodes)
    check_stats = {
        "every": check_every,
        "n": len(check_positions),
        "max_norm_error": max_norm_error,
        "max_consistency_error": max_consistency_error,
    }
    return per_byte, chunk_stats, check_stats, test_seconds


#################
# records


def _git(*args):
    """git's output, with only trailing newlines removed (leading spaces are
    part of git status --porcelain lines)."""
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.rstrip("\n")


#files which change while benchmarking without changing what is benchmarked:
#the results, and the data hashes pinned the first time a slice is loaded
NOT_CODE = ("benchmarks/results", "benchmarks/checksums.json")


def changed_files(porcelain):
    """The paths in git status --porcelain output (the new path of a rename)."""
    return [line[3:].split(" -> ")[-1] for line in porcelain.splitlines() if line.strip()]


def code_info():
    """The commit the code is at and whether anything other than the
    results and data hashes differs from it."""
    try:
        commit = _git("rev-parse", "HEAD")
        changes = _git("status", "--porcelain", "--", ".", *[":(exclude){}".format(p) for p in NOT_CODE])
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": True, "changed_files": []}
    changed = changed_files(changes)
    return {"commit": commit, "dirty": bool(changed), "changed_files": changed[:50]}


def cpu_name():
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def env_info():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": cpu_name(),
    }


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    #kilobytes on linux, bytes on macos
    return round(rss/2**20 if sys.platform == "darwin" else rss/2**10, 1)


def bench_info(dataset, offset, length, chunk_size=None, check_every=None, protocol=PROTOCOL,
               train_offset=None, train_length=None):
    """For train-test, offset and length are those of the test slice."""
    checksums = bench_data._read_checksums()
    info = {
        "dataset": dataset,
        "offset": offset,
        "length": length,
        "sha256": checksums.get(bench_data.slice_key(dataset, offset, length)),
        "protocol": protocol,
    }
    if protocol == TRAIN_TEST:
        info["train"] = {
            "offset": train_offset,
            "length": train_length,
            "sha256": checksums.get(bench_data.slice_key(dataset, train_offset, train_length)),
        }
    if chunk_size is not None:
        info["chunk_size"] = chunk_size
    if check_every is not None:
        info["check_every"] = check_every
    return info


def new_run_id(hash_):
    now = datetime.datetime.now(datetime.timezone.utc)
    return "{}-{}".format(now.strftime("%Y%m%dT%H%M%SZ"), hash_[:8])


def checkpoint_bits(per_byte, length):
    cumulative = np.cumsum(per_byte)
    points = checkpoints(length)
    return {"bytes": points, "bits": [round(float(cumulative[p - 1]), 3) for p in points]}


def run_model(label, spec, dataset="enwik9", offset=0, length=8*2**20, chunk_size=2**16,
              check_every=4096, data=None, save_per_byte=False, log=print):
    """Score the model described by spec and return the run record. data
    can be given directly (for tests), otherwise it is loaded. With
    save_per_byte, each byte's cost (-log2 p) is saved to the cache as
    runs/<run_id>.npy."""
    resolved = resolve(spec)
    hash_ = spec_hash(resolved)
    run_id = new_run_id(hash_)
    if data is None:
        data = bench_data.load(dataset, offset, length)
    length = len(data)
    model = build(resolved)
    check_interface(model, PROTOCOL)

    report_every = max(chunk_size, 2**20)
    def progress(done, bits, stats):
        if done % report_every == 0 or done == length:
            log("{:<32} {:>9} bytes  {:.4f} bits/byte  nodes {}".format(label, done, bits/done, stats.get("nodes")))

    per_byte, chunk_stats, check_stats = score_model(model, data, chunk_size, check_every, progress)
    total_bits = math.fsum(per_byte)
    seconds = check_stats.pop("seconds_total")
    nodes = [n for n in chunk_stats["nodes"] if n is not None]
    record = {
        "run_id": run_id,
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "kind": "model",
        "code": code_info(),
        "bench": bench_info(dataset, offset, length, chunk_size, check_every),
        "model": {"label": label, "spec": resolved, "spec_hash": hash_},
        "summary": {
            "bits_per_byte": total_bits/length,
            "total_bits": round(total_bits, 3),
            "compressed_bytes": math.ceil(total_bits/8),
            "peak_nodes": max(nodes) if nodes else None,
            "max_rss_mb": max_rss_mb(),
            "seconds": round(seconds, 2),
            "bytes_per_second": round(length/seconds),
        },
        "checks": check_stats,
        "checkpoints": checkpoint_bits(per_byte, length),
        "chunks": chunk_stats,
        "env": env_info(),
    }
    if save_per_byte:
        path = per_byte_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, per_byte.astype(np.float32))
        record["per_byte_cache"] = True
    return record


def run_train_test_model(label, spec, dataset="enwik9", train_offset=0, train_length=8*2**20,
                         offset=None, length=2**20, chunk_size=2**16, check_every=4096,
                         train_data=None, data=None, save_per_byte=False, log=print):
    """Train the model described by spec on [train_offset, +train_length),
    score it on the test slice [offset, +length) (by default right after the
    training slice) and return the run record. The data can be given
    directly (for tests), otherwise it is loaded."""
    if offset is None:
        offset = train_offset + train_length
    if offset < train_offset + train_length and train_offset < offset + length:
        raise BenchmarkError("the test slice overlaps the training slice")
    resolved = resolve(spec)
    if train_data is None:
        train_data = bench_data.load(dataset, train_offset, train_length)
    if data is None:
        data = bench_data.load(dataset, offset, length)
    train_length = len(train_data)
    length = len(data)
    model = build(resolved)
    check_interface(model, TRAIN_TEST)

    def trained(seconds):
        log("{:<32} trained on {} bytes in {:.1f}s, nodes {}".format(
            label, train_length, seconds, model.stats().get("nodes")))

    per_byte, chunk_stats, check_stats, timings = score_train_test(
        model, train_data, data, chunk_size, check_every, trained
    )
    log("{:<32} tested on {} bytes in {:.1f}s  {:.4f} bits/byte".format(
        label, length, timings["test_seconds"], math.fsum(per_byte)/length))
    record = train_test_record(
        label, resolved, per_byte, chunk_stats, check_stats, timings, dataset, offset, chunk_size,
        check_every, train_offset, train_length,
    )
    record["summary"].update(extra_stats(model))
    if save_per_byte:
        path = per_byte_path(record["run_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, per_byte.astype(np.float32))
        record["per_byte_cache"] = True
    return record


def extra_stats(model):
    """The model's stats other than its number of nodes, e.g. the sizes of
    its PrunedPools."""
    return {k: v for k, v in model.stats().items() if k != "nodes"}


def train_test_record(label, resolved, per_byte, chunk_stats, check_stats, timings, dataset, offset,
                      chunk_size, check_every, train_offset, train_length):
    """The record of a train-test run of the model with the resolved spec."""
    hash_ = spec_hash(resolved)
    length = len(per_byte)
    total_bits = math.fsum(per_byte)
    seconds = timings["train_seconds"] + timings["test_seconds"]
    nodes = [n for n in chunk_stats["nodes"] if n is not None]
    return {
        "run_id": new_run_id(hash_),
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "kind": "model",
        "code": code_info(),
        "bench": bench_info(dataset, offset, length, chunk_size, check_every, TRAIN_TEST,
                            train_offset, train_length),
        "model": {"label": label, "spec": resolved, "spec_hash": hash_},
        "summary": {
            "bits_per_byte": total_bits/length,
            "total_bits": round(total_bits, 3),
            "compressed_bytes": math.ceil(total_bits/8),
            "peak_nodes": max(nodes) if nodes else None,
            "max_rss_mb": max_rss_mb(),
            "seconds": round(seconds, 2),
            "train_seconds": round(timings["train_seconds"], 2),
            "test_seconds": round(timings["test_seconds"], 2),
            "bytes_per_second": round(length/timings["test_seconds"]) if timings["test_seconds"] else None,
            "train_bytes_per_second": (
                round(train_length/timings["train_seconds"]) if timings["train_seconds"] else None
            ),
        },
        "checks": check_stats,
        "checkpoints": checkpoint_bits(per_byte, length),
        "chunks": chunk_stats,
        "env": env_info(),
    }


def per_byte_path(run_id):
    return bench_data.cache_dir() / "runs" / "{}.npy".format(run_id)


def results_path(dataset, local, tuning=False):
    """The results file, or with tuning the file of estimator tuning runs."""
    name = "{}-tuning.jsonl".format(dataset) if tuning else "{}.jsonl".format(dataset)
    if local:
        return RESULTS_DIR / "local" / name
    return RESULTS_DIR / name


def run_and_record(label, spec, run_kwargs, force_local=False, protocol=PROTOCOL):
    """Run a model and append its record. Meant to run in its own process,
    so that the memory use recorded is that of this model alone."""
    if protocol == TRAIN_TEST:
        record = run_train_test_model(label, spec, **run_kwargs)
    else:
        record = run_model(label, spec, **run_kwargs)
    path = append_record(record, force_local=force_local)
    return label, record["run_id"], record["summary"]["bits_per_byte"], str(path)


def depends_on_code(record):
    """Compressor results don't depend on the phitoken code."""
    return record["kind"] == "model"


def append_record(record, force_local=False, tuning=False):
    """Append a record to the committed results file, or to the local
    (git ignored) one if the code it depends on has uncommitted changes.
    With tuning, to the file of estimator tuning runs, which is always the
    local one: grids produce many records, too many to commit. Returns the
    path."""
    local = tuning or force_local or (record["code"]["dirty"] and depends_on_code(record))
    path = results_path(record["bench"]["dataset"], local, tuning)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return path


def read_records(dataset, include_local=True):
    records = []
    paths = [results_path(dataset, False)]
    if include_local:
        paths.append(results_path(dataset, True))
    for path in paths:
        if not path.exists():
            continue
        local = path.parent.name == "local"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                record["_local"] = local
                records.append(record)
    return records

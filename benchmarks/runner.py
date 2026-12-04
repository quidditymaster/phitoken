"""Online (predict, then learn) scoring of models and the run records.

Every byte is predicted from everything before it and then learned, and
costs -log2 of the probability the model gave it. The total is the size an
arithmetic coder driven by the model would compress the data to.

Two checks guard every run, and a run which fails either is not recorded:

  normalization  every check_every bytes the model's distribution over all
                 256 byte values must sum to 1.
  consistency    the probability process gives the next byte must equal the
                 one in that distribution, i.e. process predicts before it
                 learns.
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


#################
# records


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def code_info():
    """The commit the code is at and whether anything other than the
    results differs from it."""
    try:
        commit = _git("rev-parse", "HEAD")
        changes = _git("status", "--porcelain", "--", ".", ":(exclude)benchmarks/results")
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": True, "changed_files": []}
    changed = [line[3:] for line in changes.splitlines()]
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


def bench_info(dataset, offset, length, chunk_size=None, check_every=None):
    info = {
        "dataset": dataset,
        "offset": offset,
        "length": length,
        "sha256": bench_data._read_checksums().get(bench_data.slice_key(dataset, offset, length)),
        "protocol": PROTOCOL,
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


def per_byte_path(run_id):
    return bench_data.cache_dir() / "runs" / "{}.npy".format(run_id)


def results_path(dataset, local):
    if local:
        return RESULTS_DIR / "local" / "{}.jsonl".format(dataset)
    return RESULTS_DIR / "{}.jsonl".format(dataset)


def run_and_record(label, spec, run_kwargs, force_local=False):
    """Run a model and append its record. Meant to run in its own process,
    so that the memory use recorded is that of this model alone."""
    record = run_model(label, spec, **run_kwargs)
    path = append_record(record, force_local=force_local)
    return label, record["run_id"], record["summary"]["bits_per_byte"], str(path)


def depends_on_code(record):
    """Compressor results don't depend on the phitoken code."""
    return record["kind"] == "model"


def append_record(record, force_local=False):
    """Append a record to the committed results file, or to the local
    (git ignored) one if the code it depends on has uncommitted changes.
    Returns the path."""
    local = force_local or (record["code"]["dirty"] and depends_on_code(record))
    path = results_path(record["bench"]["dataset"], local)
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

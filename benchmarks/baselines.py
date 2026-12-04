"""Standard compressors run on the same data, as reference points.

Each compressor is run separately on every checkpoint prefix of the data,
so the records have the same checkpoints as the model runs. Sizes include
the compressors' container headers, a few dozen bytes.
"""
import datetime
import hashlib
import shutil
import subprocess
import time

from . import data as bench_data
from .runner import bench_info, checkpoints, code_info, env_info, new_run_id

COMPRESSORS = {
    "gzip-9": ["gzip", "-9", "-n", "-c"],
    "bzip2-9": ["bzip2", "-9", "-c"],
    "xz-9e": ["xz", "-9e", "-c"],
    "zstd-22": ["zstd", "--ultra", "-22", "-q", "-c"],
}


def compressor_version(command):
    result = subprocess.run(
        [command[0], "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True
    )
    lines = (result.stdout or result.stderr).strip().splitlines()
    return lines[0].strip() if lines else None


def available():
    return {label: command for label, command in COMPRESSORS.items() if shutil.which(command[0])}


def run_compressor(label, dataset="enwik9", offset=0, length=8*2**20, data=None, log=print):
    command = COMPRESSORS[label]
    if data is None:
        data = bench_data.load(dataset, offset, length)
    length = len(data)
    spec = {"command": command, "version": compressor_version(command)}
    hash_ = hashlib.sha256(repr(sorted(spec.items())).encode()).hexdigest()
    points = checkpoints(length)
    bits = []
    start = time.perf_counter()
    for point in points:
        compressed = subprocess.run(command, input=data[:point], capture_output=True, check=True).stdout
        bits.append(8*len(compressed))
    seconds = time.perf_counter() - start
    log("{:<18} {:>9} bytes  {:.4f} bits/byte".format(label, length, bits[-1]/length))
    return {
        "run_id": new_run_id(hash_),
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "kind": "compressor",
        "code": code_info(),
        "bench": bench_info(dataset, offset, length),
        "model": {"label": label, "spec": spec, "spec_hash": hash_},
        "summary": {
            "bits_per_byte": bits[-1]/length,
            "total_bits": bits[-1],
            "compressed_bytes": bits[-1]//8,
            "peak_nodes": None,
            "max_rss_mb": None,
            "seconds": round(seconds, 2),
            "bytes_per_second": None,
        },
        "checkpoints": {"bytes": points, "bits": bits},
        "env": env_info(),
    }

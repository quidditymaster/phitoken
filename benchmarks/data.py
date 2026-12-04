"""Benchmark data, downloaded once into a cache directory outside the repo.

The cache directory is $PHITOKEN_DATA, or ~/.cache/phitoken by default.

The sha256 of the downloaded archive and of every slice which has been
benchmarked is pinned in checksums.json (committed with the results). The
first time a slice is used its hash is recorded, after that it is checked.
"""
import hashlib
import json
import os
import pathlib
import shutil
import urllib.request
import zipfile

DATASETS = {
    "enwik9": {
        "url": "http://mattmahoney.net/dc/enwik9.zip",
        "archive": "enwik9.zip",
        "member": "enwik9",
        "size": 10**9,
    },
}

CHECKSUMS_PATH = pathlib.Path(__file__).parent / "checksums.json"


class DataError(RuntimeError):
    pass


def cache_dir():
    return pathlib.Path(os.environ.get("PHITOKEN_DATA", "~/.cache/phitoken")).expanduser()


def _read_checksums():
    if CHECKSUMS_PATH.exists():
        return json.loads(CHECKSUMS_PATH.read_text())
    return {}


def _check_or_pin(key, digest):
    """Compare a hash with the pinned one, pinning it if there is none.
    Returns True if it was newly pinned."""
    checksums = _read_checksums()
    if key in checksums:
        if checksums[key] != digest:
            raise DataError(
                "sha256 of {} is {} but {} is pinned in {}".format(key, digest, checksums[key], CHECKSUMS_PATH)
            )
        return False
    checksums[key] = digest
    CHECKSUMS_PATH.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n")
    return True


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def archive_path(dataset):
    return cache_dir() / DATASETS[dataset]["archive"]


def fetch(dataset, log=print):
    """Download the archive of a dataset if it isn't in the cache, and check
    its hash."""
    info = DATASETS[dataset]
    path = archive_path(dataset)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        log("downloading {} to {}".format(info["url"], path))
        request = urllib.request.Request(info["url"], headers={"User-Agent": "phitoken-benchmarks"})
        with urllib.request.urlopen(request) as response, open(partial, "wb") as f:
            shutil.copyfileobj(response, f, length=1 << 22)
        partial.rename(path)
    pinned = _check_or_pin(info["archive"], _file_sha256(path))
    log("{} {} ({})".format(path, "hash pinned" if pinned else "hash ok", "new" if pinned else "matches checksums.json"))
    return path


def slice_key(dataset, offset, length):
    return "{}[{}:{}]".format(dataset, offset, offset + length)


def load(dataset, offset, length):
    """The bytes [offset, offset + length) of a dataset, checked against
    (or pinned in) checksums.json. The archive is streamed, nothing is
    extracted to disk."""
    info = DATASETS[dataset]
    if offset < 0 or length < 1 or offset + length > info["size"]:
        raise DataError("slice {} is outside of {}".format(slice_key(dataset, offset, length), dataset))
    path = archive_path(dataset)
    if not path.exists():
        raise DataError("{} is not downloaded, run: python -m benchmarks fetch".format(dataset))
    with zipfile.ZipFile(path) as archive, archive.open(info["member"]) as member:
        remaining = offset
        while remaining:
            skipped = len(member.read(min(remaining, 1 << 24)))
            if skipped == 0:
                raise DataError("{} ended early".format(dataset))
            remaining -= skipped
        data = member.read(length)
    if len(data) != length:
        raise DataError("{} ended early".format(dataset))
    _check_or_pin(slice_key(dataset, offset, length), hashlib.sha256(data).hexdigest())
    return data

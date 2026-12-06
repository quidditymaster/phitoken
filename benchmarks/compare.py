"""Tables of recorded runs."""
import math

from .runner import PROTOCOL, TRAIN_TEST, depends_on_code, format_size, read_records


def bits_per_byte_error(record):
    """One sigma uncertainty of a run's bits/byte: the standard deviation of
    the bits/byte of its chunks divided by the square root of the number of
    chunks. None if the run has fewer than two chunks (compressor runs have
    none)."""
    bits = record.get("chunks", {}).get("bits") or []
    chunk_size = record["bench"].get("chunk_size")
    length = record["bench"]["length"]
    if len(bits) < 2 or not chunk_size:
        return None
    sizes = [min(chunk_size, length - start) for start in range(0, length, chunk_size)]
    rates = [b/size for b, size in zip(bits, sizes)]
    mean = math.fsum(rates)/len(rates)
    variance = math.fsum((r - mean)**2 for r in rates)/(len(rates) - 1)
    return math.sqrt(variance/len(rates))


DEFAULT_SPEED_PENALTY = 0.075
DEFAULT_TIME_BUDGET = 600.0


def speed_adjusted_bpb(record, speed_penalty=DEFAULT_SPEED_PENALTY, time_budget=DEFAULT_TIME_BUDGET):
    """A rough estimate of the cumulative bits/byte the model would reach if
    it ran for time_budget seconds instead of over the benchmark's data,
    assuming its throughput stays the same and its cumulative bits/byte
    keeps dropping by the same amount for every doubling of the data:

        bits_per_byte + slope*log2(seconds/time_budget)

    slope is how much the run's own cumulative bits/byte dropped over its
    last doubling of the data (last_doubling_drop), between 0 and
    speed_penalty, so a model which has stopped learning gets little credit
    for being fast. speed_penalty is used if the run has no checkpoint at
    half its length. None if the run has no time."""
    seconds = record["summary"].get("seconds")
    if not seconds:
        return None
    drop = last_doubling_drop(record)
    slope = speed_penalty if drop is None else min(max(drop, 0.0), speed_penalty)
    return record["summary"]["bits_per_byte"] + slope*math.log2(seconds/time_budget)


def last_doubling_drop(record):
    """How much the cumulative bits/byte dropped over the last doubling of
    the data, the run's own version of the speed penalty. None if there is
    no checkpoint at half the length."""
    length = record["bench"]["length"]
    if record["bench"].get("protocol", PROTOCOL) != PROTOCOL or length % 2:
        #train-test checkpoints are along the test slice, not the training data
        return None
    half = _cumulative_bpb(record, length//2)
    full = _cumulative_bpb(record, length)
    if half is None or full is None:
        return None
    return half - full


def _cumulative_bpb(record, point):
    checkpoints = record["checkpoints"]
    if point in checkpoints["bytes"]:
        return checkpoints["bits"][checkpoints["bytes"].index(point)]/point
    return None


def _code_label(record):
    commit = (record["code"].get("commit") or "none")[:7]
    if record.get("_local") or (record["code"].get("dirty") and depends_on_code(record)):
        commit += "*"
    return commit


def _note(record, history):
    """Compare a run with the previous run of the same label."""
    earlier = [r for r in history if r["time"] < record["time"]]
    if not earlier:
        return ""
    previous = earlier[-1]
    if previous["model"]["spec_hash"] != record["model"]["spec_hash"]:
        return "spec changed since {}".format(previous["run_id"])
    delta = record["summary"]["bits_per_byte"] - previous["summary"]["bits_per_byte"]
    if record["summary"]["total_bits"] == previous["summary"]["total_bits"]:
        return "same bits as {}".format(_code_label(previous))
    return "CHANGED {:+.6f} bpb vs {}".format(delta, _code_label(previous))


def select(records, keys):
    """Latest run of each label, or the runs named by label or run_id prefix."""
    by_label = {}
    for record in sorted(records, key=lambda r: r["time"]):
        by_label.setdefault(record["model"]["label"], []).append(record)
    if not keys:
        return [runs[-1] for runs in by_label.values()], by_label
    chosen = []
    for key in keys:
        if key in by_label:
            chosen.append(by_label[key][-1])
            continue
        matches = [r for r in records if r["run_id"].startswith(key)]
        if not matches:
            raise KeyError("no recorded run with label or run_id {!r}".format(key))
        chosen.extend(matches)
    return chosen, by_label


def comparison_table(dataset="enwik9", offset=0, length=8*2**20, keys=(), include_local=True,
                     speed_penalty=DEFAULT_SPEED_PENALTY, time_budget=DEFAULT_TIME_BUDGET,
                     sort_by="bits", train_offset=None, train_length=None):
    """sort_by is "bits" (bits/byte) or "speed-adjusted". With train_length,
    the train-test runs trained on [train_offset, +train_length) and tested
    on [offset, +length), otherwise the online runs on [offset, +length)."""
    protocol = TRAIN_TEST if train_length is not None else PROTOCOL

    def matches(record):
        bench = record["bench"]
        if bench["offset"] != offset or bench["length"] != length:
            return False
        if bench.get("protocol", PROTOCOL) != protocol:
            return False
        if protocol == TRAIN_TEST:
            return bench["train"]["offset"] == train_offset and bench["train"]["length"] == train_length
        return True

    records = [r for r in read_records(dataset, include_local) if matches(r)]
    if protocol == TRAIN_TEST:
        where = "{} trained on [{}:{}], tested on [{}:{}]".format(
            dataset, train_offset, train_offset + train_length, offset, offset + length)
    else:
        where = "{} [{}:{}]".format(dataset, offset, offset + length)
    if not records:
        return "no {} runs recorded for {}".format(protocol, where)
    chosen, by_label = select(records, keys)
    def adjusted(record):
        return speed_adjusted_bpb(record, speed_penalty, time_budget)

    if sort_by == "speed-adjusted":
        chosen.sort(key=lambda r: (adjusted(r) is None, adjusted(r) or 0.0))
    elif sort_by == "bits":
        chosen.sort(key=lambda r: r["summary"]["bits_per_byte"])
    else:
        raise ValueError("sort_by must be 'bits' or 'speed-adjusted'")
    budget_label = "@{:g}s".format(time_budget)

    points = [p for p in [2**16, 2**18, 2**20, 2**22] if p < length] + [length]
    header = ["label", "code"] + [format_size(p) for p in points] + [
        "±1σ", "drop/2x", "seconds", budget_label, "nodes", "MB", "kB/s", "note"
    ]
    rows = []
    for record in chosen:
        summary = record["summary"]
        bpb = [_cumulative_bpb(record, p) for p in points]
        error = bits_per_byte_error(record)
        drop = last_doubling_drop(record)
        speed_adjusted = adjusted(record)
        rows.append(
            [record["model"]["label"], _code_label(record)]
            + ["{:.4f}".format(v) if v is not None else "-" for v in bpb]
            + [
                "{:.4f}".format(error) if error is not None else "-",
                "{:+.3f}".format(drop) if drop is not None else "-",
                "{:.0f}".format(summary["seconds"]) if summary.get("seconds") else "-",
                "{:.4f}".format(speed_adjusted) if speed_adjusted is not None else "-",
                "{:,}".format(summary["peak_nodes"]) if summary.get("peak_nodes") else "-",
                "{:.0f}".format(summary["max_rss_mb"]) if summary.get("max_rss_mb") else "-",
                "{:.0f}".format(summary["bytes_per_second"]/1000) if summary.get("bytes_per_second") else "-",
                _note(record, by_label[record["model"]["label"]]),
            ]
        )
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    numeric = set(range(2, len(header) - 1))
    lines = []
    for row in [header] + rows:
        cells = [
            str(cell).rjust(widths[i]) if i in numeric else str(cell).ljust(widths[i])
            for i, cell in enumerate(row)
        ]
        lines.append("  ".join(cells).rstrip())
    title = (
        "{}, cumulative bits/byte at each checkpoint (* = uncommitted code)\n"
        "±1σ: of the full-length value, from the spread between chunks\n"
        "drop/2x: how much the cumulative bits/byte fell over the last doubling of the data\n"
        "{}: rough bits/byte after {:g} seconds of running, bits/byte + slope*log2(seconds/{:g}),"
        " slope = drop/2x clipped to [0, {:g}] (--speed-penalty, --time-budget)"
    ).format(where, budget_label, time_budget, time_budget, speed_penalty)
    if protocol == TRAIN_TEST:
        title += ("\nseconds: training plus testing, checkpoints are along the test slice, and @{:g}s"
                  " uses the full speed penalty".format(time_budget))
    return "\n".join([title, ""] + lines)

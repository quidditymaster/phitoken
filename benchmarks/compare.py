"""Tables of recorded runs."""
from .runner import depends_on_code, format_size, read_records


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


def comparison_table(dataset="enwik9", offset=0, length=8*2**20, keys=(), include_local=True):
    records = [
        r for r in read_records(dataset, include_local)
        if r["bench"]["offset"] == offset and r["bench"]["length"] == length
    ]
    if not records:
        return "no runs recorded for {} [{}:{}]".format(dataset, offset, offset + length)
    chosen, by_label = select(records, keys)
    chosen.sort(key=lambda r: r["summary"]["bits_per_byte"])

    points = [p for p in [2**16, 2**18, 2**20, 2**22] if p < length] + [length]
    header = ["label", "code"] + [format_size(p) for p in points] + ["nodes", "MB", "kB/s", "note"]
    rows = []
    for record in chosen:
        summary = record["summary"]
        bpb = [_cumulative_bpb(record, p) for p in points]
        rows.append(
            [record["model"]["label"], _code_label(record)]
            + ["{:.4f}".format(v) if v is not None else "-" for v in bpb]
            + [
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
    title = "{} [{}:{}], cumulative bits/byte at each checkpoint (* = uncommitted code)".format(
        dataset, offset, offset + length
    )
    return "\n".join([title, ""] + lines)

"""python -m benchmarks {fetch,list,run,tune,baselines,compare} ..."""
import argparse
import json
import multiprocessing
import sys

from . import baselines, data
from .compare import DEFAULT_SPEED_PENALTY, DEFAULT_TIME_BUDGET, comparison_table
from .configs import CONFIGS
from .runner import PROTOCOL, TRAIN_TEST, BenchmarkError, append_record, parse_size, run_and_record
from .spec import canonical_json, resolve, spec_hash


def resolve_slices(args):
    """Fill in the offset and length of the evaluated slice: online they
    default to [0, 8MiB), train-test the test slice defaults to the 1MiB
    right after the training slice."""
    train_length = getattr(args, "train_length", None)
    if train_length is None:
        args.offset = 0 if args.offset is None else args.offset
        args.length = 8*2**20 if args.length is None else args.length
    else:
        args.offset = args.train_offset + train_length if args.offset is None else args.offset
        args.length = 2**20 if args.length is None else args.length


def cmd_fetch(args):
    data.fetch(args.dataset)
    data.load(args.dataset, args.offset, args.length)
    print("slice {} ok".format(data.slice_key(args.dataset, args.offset, args.length)))


def cmd_list(args):
    for label, spec in CONFIGS.items():
        resolved = resolve(spec)
        print("{:<32} {}".format(label, spec_hash(resolved)[:12]))
        if args.verbose:
            print("    " + canonical_json(resolved))


def cmd_run(args):
    labels = list(CONFIGS) if args.labels == ["all"] else args.labels
    unknown = [label for label in labels if label not in CONFIGS]
    if unknown:
        sys.exit("unknown configs {}, see: python -m benchmarks list".format(unknown))
    #check the data (and pin its hash) once before starting
    data.load(args.dataset, args.offset, args.length)
    run_kwargs = dict(
        dataset=args.dataset, offset=args.offset, length=args.length, chunk_size=args.chunk,
        check_every=args.check_every, save_per_byte=args.cache_log_probs,
    )
    protocol = PROTOCOL
    if args.train_length is not None:
        protocol = TRAIN_TEST
        data.load(args.dataset, args.train_offset, args.train_length)
        run_kwargs.update(train_offset=args.train_offset, train_length=args.train_length)
    failures = 0
    #a fresh process per config, so the recorded memory use is that config's alone
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=args.jobs, maxtasksperchild=1) as pool:
        pending = {
            label: pool.apply_async(run_and_record, (label, CONFIGS[label], run_kwargs, args.local, protocol))
            for label in labels
        }
        for label, result in pending.items():
            try:
                label, run_id, bpb, path = result.get()
                print("recorded {} {} {:.4f} bits/byte -> {}".format(label, run_id, bpb, path))
            except BenchmarkError as error:
                failures += 1
                print("FAILED {}: {}".format(label, error))
    if failures:
        sys.exit(1)


def cmd_tune(args):
    from .compare import bits_per_byte_error
    from .tune import parse_grid, tune

    if args.label not in CONFIGS:
        sys.exit("unknown config {}, see: python -m benchmarks list".format(args.label))
    try:
        grid = parse_grid(args.grid)
    except ValueError as error:
        sys.exit(str(error))
    data.load(args.dataset, args.train_offset, args.train_length)
    data.load(args.dataset, args.offset, args.length)
    try:
        results = tune(
            args.label, CONFIGS[args.label], grid, dataset=args.dataset, train_offset=args.train_offset,
            train_length=args.train_length, offset=args.offset, length=args.length, chunk_size=args.chunk,
            check_every=args.check_every, jobs=args.jobs, force_local=args.local,
        )
    except BenchmarkError as error:
        sys.exit("FAILED {}: {}".format(args.label, error))
    names = list(grid)
    header = names + ["bits/byte", "±1σ", "test s"]
    rows = [
        [json.dumps(params[n]) for n in names]
        + ["{:.4f}".format(bpb), "{:.4f}".format(bits_per_byte_error(record) or 0.0),
           "{:.1f}".format(record["summary"]["test_seconds"])]
        for params, bpb, record in results
    ]
    widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(cell.rjust(widths[i]) for i, cell in enumerate(row)))
    print("recorded {} runs in the tuning results ({}-tuning.jsonl)".format(len(results), args.dataset))


def cmd_baselines(args):
    compressors = baselines.available()
    if args.labels:
        compressors = {label: compressors[label] for label in args.labels}
    payload = data.load(args.dataset, args.offset, args.length)
    for label in compressors:
        record = baselines.run_compressor(label, args.dataset, args.offset, args.length, data=payload)
        print("recorded {} -> {}".format(label, append_record(record, force_local=args.local)))


def cmd_compare(args):
    print(comparison_table(
        args.dataset, args.offset, args.length, args.keys, not args.committed_only,
        speed_penalty=args.speed_penalty, time_budget=args.time_budget, sort_by=args.sort,
        train_offset=args.train_offset, train_length=args.train_length,
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_data_args(p):
        p.add_argument("--dataset", default="enwik9", choices=sorted(data.DATASETS))
        p.add_argument("--offset", type=parse_size, default=None,
                       help="start of the evaluated (test) slice, default 0, or right after the training slice")
        p.add_argument("--length", type=parse_size, default=None,
                       help="length of the evaluated (test) slice, default 8MiB, or 1MiB with --train-length")

    def add_train_args(p):
        p.add_argument("--train-length", type=parse_size, default=None,
                       help="train once on this many bytes, then score the test slice without learning"
                            " (the train-test protocol), instead of online")
        p.add_argument("--train-offset", type=parse_size, default=0, help="start of the training slice")

    p = sub.add_parser("fetch", help="download the data and check (or pin) its hashes")
    add_data_args(p)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("list", help="list the configs")
    p.add_argument("-v", "--verbose", action="store_true", help="print the resolved specs")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("run", help="run configs and record the results")
    p.add_argument("labels", nargs="+", help="config labels, or 'all'")
    add_data_args(p)
    add_train_args(p)
    p.add_argument("--chunk", type=parse_size, default=2**16, help="bytes per recorded chunk")
    p.add_argument("--check-every", type=parse_size, default=4096)
    p.add_argument("-j", "--jobs", type=int, default=1, help="configs to run in parallel")
    p.add_argument("--local", action="store_true", help="record in the git ignored results file")
    p.add_argument(
        "--cache-log-probs", action="store_true",
        help="save each byte's cost (-log2 p, float32) to ~/.cache/phitoken/runs/<run_id>.npy",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "tune", help="train a config once (train-test) and score a grid of estimator parameters on it",
    )
    p.add_argument("label", help="config label")
    p.add_argument(
        "--grid", action="append", required=True, metavar="NAME=[VALUES]",
        help="estimator argument and a JSON list of values, e.g. 'discount=[0.3,0.45]'; repeat for"
             " more arguments, the grid is every combination",
    )
    add_data_args(p)
    p.add_argument("--train-length", type=parse_size, required=True)
    p.add_argument("--train-offset", type=parse_size, default=0, help="start of the training slice")
    p.add_argument("--chunk", type=parse_size, default=2**16, help="bytes per recorded chunk")
    p.add_argument("--check-every", type=parse_size, default=4096)
    p.add_argument("-j", "--jobs", type=int, default=1, help="grid points to score in parallel")
    p.add_argument("--local", action="store_true", help="record in the git ignored results file")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("baselines", help="run the standard compressors")
    p.add_argument("labels", nargs="*", help="compressor labels, default all available")
    add_data_args(p)
    p.add_argument("--local", action="store_true")
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("compare", help="table of recorded runs")
    p.add_argument("keys", nargs="*", help="labels or run_id prefixes, default the latest run of every label")
    add_data_args(p)
    add_train_args(p)
    p.add_argument("--committed-only", action="store_true")
    p.add_argument(
        "--speed-penalty", type=float, default=DEFAULT_SPEED_PENALTY,
        help="bits/byte gained per doubling of the data a model runs through, used to trade "
             "speed against bits/byte (default %(default)s)",
    )
    p.add_argument(
        "--time-budget", type=float, default=DEFAULT_TIME_BUDGET,
        help="seconds of running the speed adjusted bits/byte is for (default %(default)s)",
    )
    p.add_argument("--sort", choices=["bits", "speed-adjusted"], default="bits")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    if hasattr(args, "offset"):
        resolve_slices(args)
    args.func(args)


if __name__ == "__main__":
    main()

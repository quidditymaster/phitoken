"""Estimator parameter grids on a model trained once (train-test protocol).

Training doesn't depend on the estimator's parameters (unless something used
in training refers to the estimator, e.g. an EntropyPruner, which tune
refuses), so a model is trained once and then, for each point of the grid,
given a new estimator built from the config's estimator spec with the
point's parameters, on the same tree, and scored on the test slice. Each
point is recorded with the spec it corresponds to, the same record a
train-test run of that spec from scratch would give (with the shared
training time), in results/<dataset>-tuning.jsonl.
"""
import copy
import itertools
import json
import math
import multiprocessing
import time

from . import data as bench_data
from .runner import (
    TRAIN_TEST, BenchmarkError, append_record, check_interface, extra_stats, score_test,
    train_test_record,
)
from .spec import build, resolve

#the argument of the model the estimator is passed as
ESTIMATOR_ARGS = ("estimator", "probability_estimator")


def estimator_arg(resolved):
    args = resolved.get("args", {})
    names = [name for name in ESTIMATOR_ARGS if name in args]
    if len(names) != 1:
        raise BenchmarkError("can't tell which argument of {} is the estimator".format(resolved.get("class")))
    return names[0]


def _refs(spec):
    if isinstance(spec, list):
        for value in spec:
            yield from _refs(value)
    elif isinstance(spec, dict):
        if "ref" in spec:
            yield spec["ref"]
        for value in spec.get("args", {}).values():
            yield from _refs(value)


def check_training_ignores_estimator(resolved, name):
    """Refuse a spec in which anything other than the model itself uses the
    estimator, since its parameters could then change the trained tree."""
    for arg, value in resolved["args"].items():
        if arg == name:
            continue
        for ref in _refs(value):
            if ref.split(".")[0] == name:
                raise BenchmarkError(
                    "{} refers to the estimator ({!r}), so training depends on the estimator's"
                    " parameters and can't be shared between them".format(arg, ref)
                )


def parse_grid(items):
    """["discount=[0.3,0.45]", "concentration=[8,16]"] -> {name: [values]}.
    Each value is JSON, so a per-depth list is e.g. discount=[[0.6,0.4],0.3]."""
    grid = {}
    for item in items:
        name, sep, values = item.partition("=")
        if not sep:
            raise ValueError("expected name=[values], got {!r}".format(item))
        values = json.loads(values)
        if not isinstance(values, list) or not values:
            raise ValueError("the values of {} must be a non-empty JSON list".format(name))
        grid[name.strip()] = values
    return grid


def grid_points(grid):
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]


def spec_with(resolved, name, params):
    """The resolved spec with the estimator's arguments replaced by params."""
    spec = copy.deepcopy(resolved)
    estimator_args = spec["args"][name].get("args", {})
    unknown = set(params) - set(estimator_args)
    if unknown:
        raise BenchmarkError("the estimator {} has no arguments {}".format(
            spec["args"][name].get("class"), sorted(unknown)))
    estimator_args.update(params)
    return resolve(spec)


def swap_estimator(model, spec, name):
    """Give model a new estimator built from spec's estimator spec, on the
    objects (the tree) model was built with."""
    scope = {}
    for arg in spec["args"]:
        if arg == name:
            break
        scope[arg] = getattr(model, arg)
    setattr(model, name, build(spec["args"][name], scope))


#the trained model and test data, shared with forked workers
_shared = {}


def _score_point(args):
    point_spec, name, chunk_size, check_every = args
    model = _shared["model"]
    swap_estimator(model, point_spec, name)
    return score_test(model, _shared["test"], chunk_size, check_every)


def tune(label, spec, grid, dataset="enwik9", train_offset=0, train_length=8*2**20, offset=None,
         length=2**20, chunk_size=2**16, check_every=4096, jobs=1, force_local=False, record=True,
         train_data=None, data=None, log=print):
    """Train the model of spec once, score every point of grid ({estimator
    argument: [values]}) on the test slice and record each. Returns
    [(params, bits_per_byte, record)] sorted by bits/byte."""
    if offset is None:
        offset = train_offset + train_length
    if offset < train_offset + train_length and train_offset < offset + length:
        raise BenchmarkError("the test slice overlaps the training slice")
    resolved = resolve(spec)
    name = estimator_arg(resolved)
    check_training_ignores_estimator(resolved, name)
    points = grid_points(grid)
    point_specs = [spec_with(resolved, name, params) for params in points]
    if train_data is None:
        train_data = bench_data.load(dataset, train_offset, train_length)
    if data is None:
        data = bench_data.load(dataset, offset, length)
    train_length = len(train_data)

    model = build(resolved)
    check_interface(model, TRAIN_TEST)
    start = time.perf_counter()
    model.train(train_data)
    train_seconds = time.perf_counter() - start
    log("{} trained on {} bytes in {:.1f}s, nodes {}, scoring {} grid points".format(
        label, train_length, train_seconds, model.stats().get("nodes"), len(points)))

    stats = extra_stats(model)
    _shared["model"] = model
    _shared["test"] = data
    work = [(point_spec, name, chunk_size, check_every) for point_spec in point_specs]
    try:
        if jobs > 1:
            #forked workers share the trained tree (copy on write)
            with multiprocessing.get_context("fork").Pool(jobs) as pool:
                scores = pool.map(_score_point, work, chunksize=1)
        else:
            scores = [_score_point(item) for item in work]
    finally:
        _shared.clear()

    results = []
    for params, point_spec, (per_byte, chunk_stats, check_stats, test_seconds) in zip(points, point_specs, scores):
        timings = {"train_seconds": train_seconds, "test_seconds": test_seconds}
        point_record = train_test_record(
            label, point_spec, per_byte, chunk_stats, check_stats, timings, dataset, offset,
            chunk_size, check_every, train_offset, train_length,
        )
        point_record["summary"].update(stats)
        point_record["tuning"] = {"base_label": label, "params": params, "grid": grid, "shared_training": True}
        if record:
            append_record(point_record, force_local=force_local, tuning=True)
        bpb = math.fsum(per_byte)/len(per_byte)
        results.append((params, bpb, point_record))
    results.sort(key=lambda r: r[1])
    return results

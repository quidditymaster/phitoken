import json
import random
import zipfile

import pytest

import phitoken as phit
from benchmarks import data as bench_data
from benchmarks import runner
from benchmarks.configs import CONFIGS, interpolated
from benchmarks.spec import SpecError, build, resolve, spec_hash


def sample_bytes(n, seed=0):
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefgh") for _ in range(rng.randint(1, 6))) for _ in range(40)]
    out = b""
    while len(out) < n:
        out += rng.choice(words) + rng.choice([b" ", b"\n", b"<tag>"])
    return out[:n]


#################
# specs

def test_resolve_fills_in_every_default():
    resolved = resolve(interpolated(3))
    counter = resolved["args"]["counter"]
    assert counter["class"] == "phitoken.markov.SuffixCounter"
    assert counter["args"]["max_depth"] == 4
    assert counter["args"]["node_class"] == {"import": "phitoken.markov.MarkovNode"}
    assert counter["args"]["max_nodes"] is None
    estimator = resolved["args"]["estimator"]["args"]
    assert estimator["root"] == {"ref": "counter.root"}
    assert estimator["max_context"] is None
    #resolving is idempotent
    assert resolve(resolved) == resolved


def test_spec_hash_tracks_arguments_and_classes():
    base = spec_hash(resolve(interpolated(3)))
    assert spec_hash(resolve(interpolated(3))) == base
    assert spec_hash(resolve(interpolated(3, discount=0.5))) != base
    assert spec_hash(resolve(interpolated(4))) != base
    other_estimator = interpolated(3)
    other_estimator["args"]["estimator"] = {
        "class": "phitoken.markov.LongestMatchingPrefixEstimator",
        "args": {"root": {"ref": "counter.root"}, "vocab_size": 256},
    }
    assert spec_hash(resolve(other_estimator)) != base


def test_build_wires_refs():
    model = build(resolve(interpolated(2)))
    assert isinstance(model, phit.StreamingMarkovModel)
    assert model.estimator.root is model.counter.root
    assert model.counter.max_depth == 3


@pytest.mark.parametrize("bad", [
    {"class": "phitoken.markov.SuffixCounter", "args": {}},
    {"class": "phitoken.markov.SuffixCounter", "args": {"max_depth": 2, "colour": "red"}},
    {"class": "phitoken.markov.NoSuchThing"},
    {"class": "phitoken.markov.SuffixCounter", "args": {"max_depth": {"weird": 1}}},
])
def test_bad_specs(bad):
    with pytest.raises(SpecError):
        resolve(bad)


def test_ref_to_something_not_built_yet():
    with pytest.raises(SpecError):
        build({"class": "phitoken.markov.InterpolatedEstimator", "args": {"root": {"ref": "counter.root"}}})


@pytest.mark.parametrize("label", sorted(CONFIGS))
def test_every_config_resolves_and_builds(label):
    model = build(resolve(CONFIGS[label]))
    runner.check_interface(model, runner.TRAIN_TEST)
    if not label.startswith("batch-"):
        runner.check_interface(model, runner.PROTOCOL)


#################
# scoring

@pytest.mark.parametrize("label", ["order0-kt", "interp-o3", "longest-o4"])
def test_run_model_record(label):
    data = sample_bytes(5000)
    record = runner.run_model(
        label, CONFIGS[label], data=data, chunk_size=1024, check_every=97,
        save_per_byte=False, log=lambda *a: None,
    )
    assert record["model"]["spec"] == resolve(CONFIGS[label])
    assert record["checks"]["n"] == len(range(97//2, len(data), 97))
    assert record["checks"]["max_norm_error"] < 1e-9
    assert len(record["chunks"]["bits"]) == 5
    assert sum(record["chunks"]["bits"]) == pytest.approx(record["summary"]["total_bits"])
    assert record["checkpoints"]["bytes"] == [len(data)]
    assert 0 < record["summary"]["bits_per_byte"] < 8.5
    json.dumps(record)


def test_bits_per_byte_error():
    from benchmarks.compare import bits_per_byte_error
    record = {"bench": {"length": 10, "chunk_size": 4}, "chunks": {"bits": [8.0, 16.0, 6.0]}}
    #chunk rates 2, 4 and 3 (the last chunk is 2 bytes), sample sd 1
    assert bits_per_byte_error(record) == pytest.approx(1/3**0.5)
    assert bits_per_byte_error({"bench": {"length": 10, "chunk_size": 10}, "chunks": {"bits": [5.0]}}) is None
    assert bits_per_byte_error({"bench": {"length": 10}}) is None


@pytest.mark.parametrize("label", [
    "order0-kt", "interp-o3", "longest-o4", "batch-sliding-o6-d0.3-c16", "batch-novel-o6-d0.3-c16",
])
def test_train_test_record(label):
    train, test = sample_bytes(6000, seed=2), sample_bytes(3000, seed=3)
    record = runner.run_train_test_model(
        label, CONFIGS[label], train_offset=0, train_length=len(train), offset=len(train),
        length=len(test), train_data=train, data=test, chunk_size=1024, check_every=97,
        log=lambda *a: None,
    )
    assert record["bench"]["protocol"] == runner.TRAIN_TEST
    assert record["bench"]["train"]["length"] == len(train)
    assert record["bench"]["length"] == len(test)
    assert record["checks"]["n"] == len(range(97//2, len(test), 97))
    assert record["checks"]["max_norm_error"] < 1e-9
    assert len(record["chunks"]["bits"]) == 3
    assert sum(record["chunks"]["bits"]) == pytest.approx(record["summary"]["total_bits"])
    assert 0 < record["summary"]["bits_per_byte"] < 8.5
    json.dumps(record)


def test_train_test_streaming_and_sliding_window_models_agree():
    """The streaming counter builds the same tree as counting every window
    of the training data at once, so both score the same."""
    train, test = sample_bytes(8000, seed=4), sample_bytes(2000, seed=5)
    bits = []
    for label in ["interp-o6-d0.3-c16", "batch-sliding-o6-d0.3-c16"]:
        model = build(resolve(CONFIGS[label]))
        per_byte, _, _, _ = runner.score_train_test(model, train, test, chunk_size=512, check_every=101)
        bits.append(per_byte)
    assert list(bits[0]) == pytest.approx(list(bits[1]), rel=1e-12)


def test_train_test_learning_from_the_test_slice_is_caught():
    class Cheat(object):
        def __init__(self):
            self.model = build(resolve(CONFIGS["order0-kt"]))

        def train(self, seq):
            self.model.train(seq)

        def calc_probs(self, seq):
            probs = self.model.calc_probs(seq)
            self.model.train(seq)
            return probs

        def distribution(self, seq, end, symbols):
            return self.model.distribution(seq, end, symbols)

        def stats(self):
            return {}

    with pytest.raises(runner.BenchmarkError):
        runner.score_train_test(Cheat(), sample_bytes(1000), sample_bytes(1000, seed=1), check_every=0)


def test_train_test_slices_must_not_overlap():
    with pytest.raises(runner.BenchmarkError):
        runner.run_train_test_model(
            "order0-kt", CONFIGS["order0-kt"], train_offset=0, train_length=1000, offset=500, length=1000,
            train_data=b"a"*1000, data=b"b"*1000, log=lambda *a: None,
        )


@pytest.mark.parametrize("label", ["interp-o3", "batch-sliding-o6-d0.3-c16", "interp-o4-cap1M"])
def test_tune_matches_training_each_point_from_scratch(label, monkeypatch):
    """Scoring a grid on one trained tree gives the same bits as training a
    model with each point's spec from scratch."""
    from benchmarks import tune
    train, test = sample_bytes(6000, seed=6), sample_bytes(2000, seed=7)
    grid = {"discount": [0.3, [0.6, 0.4]], "concentration": [1.0, 8.0]}
    spec = CONFIGS[label]
    if label == "interp-o4-cap1M":
        #small enough to prune on this little data
        spec = interpolated(4, max_nodes=2000, prune_threshold=500, when_full="prune")
    for jobs in (1, 2):
        results = tune.tune(
            label, spec, grid, train_offset=0, train_length=len(train), offset=len(train),
            length=len(test), train_data=train, data=test, chunk_size=512, check_every=97,
            jobs=jobs, record=False, log=lambda *a: None,
        )
        assert len(results) == 4
        for params, bpb, record in results:
            assert record["tuning"]["params"] == params
            scratch = runner.run_train_test_model(
                label, record["model"]["spec"], train_offset=0, train_length=len(train),
                offset=len(train), length=len(test), train_data=train, data=test, chunk_size=512,
                check_every=97, log=lambda *a: None,
            )
            assert scratch["model"]["spec_hash"] == record["model"]["spec_hash"]
            assert scratch["summary"]["total_bits"] == pytest.approx(record["summary"]["total_bits"], rel=1e-12)


def test_tune_refuses_estimator_dependent_training():
    from benchmarks import tune
    with pytest.raises(runner.BenchmarkError):
        tune.tune(
            "x", CONFIGS["interp-o6-cap1M-entropy-refill"], {"discount": [0.5]}, train_offset=0,
            train_length=100, offset=100, length=100, train_data=b"a"*100, data=b"b"*100,
            record=False, log=lambda *a: None,
        )
    with pytest.raises(runner.BenchmarkError):
        tune.tune(
            "x", CONFIGS["interp-o3"], {"no_such_argument": [1]}, train_offset=0, train_length=100,
            offset=100, length=100, train_data=b"a"*100, data=b"b"*100, record=False, log=lambda *a: None,
        )


def test_parse_grid():
    from benchmarks.tune import grid_points, parse_grid
    grid = parse_grid(["discount=[0.3, [0.6, 0.4]]", "concentration=[8]"])
    assert grid == {"discount": [0.3, [0.6, 0.4]], "concentration": [8]}
    assert grid_points(grid) == [{"discount": 0.3, "concentration": 8}, {"discount": [0.6, 0.4], "concentration": 8}]
    with pytest.raises(ValueError):
        parse_grid(["discount=0.3"])


def test_changed_files_keeps_the_first_character():
    porcelain = " M benchmarks/runner.py\nM  phitoken/markov.py\n?? new.py\nR  old.py -> moved.py"
    assert runner.changed_files(porcelain) == [
        "benchmarks/runner.py", "phitoken/markov.py", "new.py", "moved.py",
    ]
    assert runner.changed_files("") == []


def test_speed_adjusted_bits_per_byte():
    from benchmarks.compare import last_doubling_drop, speed_adjusted_bpb

    def record(half_bits, seconds=40.0):
        return {
            "bench": {"length": 8},
            "summary": {"bits_per_byte": 2.0, "seconds": seconds},
            "checkpoints": {"bytes": [4, 8], "bits": [half_bits, 16.0]},
        }

    #own drop 0.05 per doubling, under the penalty
    assert last_doubling_drop(record(8.2)) == pytest.approx(0.05)
    assert speed_adjusted_bpb(record(8.2), 0.1, 10.0) == pytest.approx(2.1)
    assert speed_adjusted_bpb(record(8.2), 0.1, 40.0) == pytest.approx(2.0)
    assert speed_adjusted_bpb(record(8.2), 0.1, 160.0) == pytest.approx(1.9)
    #own drop 0.5, clipped to the penalty
    assert speed_adjusted_bpb(record(10.0), 0.1, 160.0) == pytest.approx(1.8)
    #getting worse, no credit for speed
    assert speed_adjusted_bpb(record(7.0), 0.1, 160.0) == pytest.approx(2.0)
    #no checkpoint at half the length, the penalty
    no_half = record(8.2)
    no_half["checkpoints"] = {"bytes": [8], "bits": [16.0]}
    assert speed_adjusted_bpb(no_half, 0.1, 160.0) == pytest.approx(1.8)
    assert speed_adjusted_bpb({"summary": {"bits_per_byte": 2.0, "seconds": None}}) is None
    #train-test checkpoints are along the test slice, the full penalty is used
    train_test = record(8.2)
    train_test["bench"]["protocol"] = runner.TRAIN_TEST
    assert last_doubling_drop(train_test) is None
    assert speed_adjusted_bpb(train_test, 0.1, 160.0) == pytest.approx(1.8)


def test_chunking_and_checks_do_not_change_the_bits():
    data = sample_bytes(6000, seed=1)
    totals = set()
    for chunk_size, check_every in [(64, 0), (1000, 13), (6000, 500)]:
        model = build(resolve(interpolated(4)))
        per_byte, _, _ = runner.score_model(model, data, chunk_size, check_every)
        totals.add(float(per_byte.sum()))
    assert len(totals) == 1


class Unnormalized(object):
    def process(self, seq):
        return [0.5 for _ in seq]

    def next_distribution(self, symbols):
        return [0.5 for _ in symbols]

    def stats(self):
        return {}


class LearnsBeforePredicting(object):
    def __init__(self):
        self.inner = build(resolve(interpolated(2)))

    def process(self, seq):
        probs = []
        for symbol in seq:
            self.inner.update(symbol)
            probs.append(self.inner.prob(symbol))
        return probs

    def next_distribution(self, symbols):
        return self.inner.next_distribution(symbols)

    def stats(self):
        return {}


@pytest.mark.parametrize("model", [Unnormalized(), LearnsBeforePredicting()])
def test_checks_catch_bad_models(model):
    with pytest.raises(runner.BenchmarkError):
        runner.score_model(model, sample_bytes(3000), 512, 100)


def test_parse_and_format_sizes():
    assert runner.parse_size("8MiB") == 8*2**20
    assert runner.parse_size("64KiB") == 2**16
    assert runner.parse_size("1e6") == 10**6
    assert runner.parse_size("2M") == 2*10**6
    assert runner.format_size(2**23) == "8MiB"
    assert runner.checkpoints(2**18) == [2**16, 2**17, 2**18]
    assert runner.checkpoints(300000) == [2**16, 2**17, 2**18, 300000]


#################
# data and results files

@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    payload = sample_bytes(50000, seed=2)
    monkeypatch.setenv("PHITOKEN_DATA", str(tmp_path / "cache"))
    monkeypatch.setitem(bench_data.DATASETS, "fake", {
        "url": None, "archive": "fake.zip", "member": "fake", "size": len(payload),
    })
    monkeypatch.setattr(bench_data, "CHECKSUMS_PATH", tmp_path / "checksums.json")
    (tmp_path / "cache").mkdir()
    with zipfile.ZipFile(tmp_path / "cache" / "fake.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("fake", payload)
    return payload


def test_load_streams_slices_and_pins_hashes(fake_dataset, tmp_path):
    assert bench_data.load("fake", 1000, 2000) == fake_dataset[1000:3000]
    pinned = json.loads((tmp_path / "checksums.json").read_text())
    assert list(pinned) == ["fake[1000:3000]"]
    #a second load checks against the pinned hash
    assert bench_data.load("fake", 1000, 2000) == fake_dataset[1000:3000]
    pinned["fake[1000:3000]"] = "0"*64
    (tmp_path / "checksums.json").write_text(json.dumps(pinned))
    with pytest.raises(bench_data.DataError):
        bench_data.load("fake", 1000, 2000)
    with pytest.raises(bench_data.DataError):
        bench_data.load("fake", 49000, 2000)


def test_records_go_to_local_file_when_code_is_dirty(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    record = {"kind": "model", "code": {"dirty": True}, "bench": {"dataset": "fake"}, "time": "t", "run_id": "r"}
    assert runner.append_record(record) == tmp_path / "local" / "fake.jsonl"
    record = dict(record, code={"dirty": False})
    assert runner.append_record(record) == tmp_path / "fake.jsonl"
    compressor = dict(record, kind="compressor", code={"dirty": True})
    assert runner.append_record(compressor) == tmp_path / "fake.jsonl"
    assert len(runner.read_records("fake")) == 3
    assert len(runner.read_records("fake", include_local=False)) == 2

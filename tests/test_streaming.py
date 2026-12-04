import random

import pytest

import phitoken as phit
from phitoken.markov import count_subtree_nodes, iter_nodes


def tree_signature(node):
    return (
        node.N,
        node.terminal_count,
        node.unrepresented,
        {symbol: tree_signature(child) for symbol, child in node.children.items()},
    )


def random_text(n, seed=0, alphabet="abcde "):
    rng = random.Random(seed)
    words = ["".join(rng.choice(alphabet[:-1]) for _ in range(rng.randint(1, 4))) for _ in range(12)]
    text = ""
    while len(text) < n:
        text += rng.choice(words) + " "
    return list(text[:n].encode())


def batch_tree(seq, width):
    model = phit.MarkovModel(subsequence_sampler=phit.SlidingWindowSampler(width=width))
    model.update(seq)
    return model.root


def make_model(max_depth, kind="interpolated", **counter_kwargs):
    counter = phit.SuffixCounter(max_depth=max_depth, **counter_kwargs)
    if kind == "interpolated":
        estimator = phit.InterpolatedEstimator(counter.root, vocab_size=256)
    else:
        estimator = phit.LongestMatchingPrefixEstimator(counter.root, vocab_size=256)
    return phit.StreamingMarkovModel(counter, estimator)


def assert_consistent(root):
    for node in iter_nodes(root):
        assert node.children_total() + node.unrepresented == node.continuation_count


@pytest.mark.parametrize("max_depth", [1, 2, 4, 7])
def test_stream_tree_matches_batch_sliding_windows(max_depth):
    seq = random_text(300)
    counter = phit.SuffixCounter(max_depth=max_depth)
    for i, symbol in enumerate(seq):
        counter.update(symbol)
        if i in (0, 1, 2, 50, len(seq) - 1):
            assert tree_signature(counter.root) == tree_signature(batch_tree(seq[:i+1], max_depth))
    assert counter.n_nodes == count_subtree_nodes(counter.root)


@pytest.mark.parametrize("kind", ["interpolated", "longest"])
def test_stream_predictions_match_batch_estimator(kind):
    seq = random_text(120, seed=1)
    max_depth = 4
    model = make_model(max_depth, kind)
    probs = model.process(seq)
    for i in range(len(seq)):
        root = batch_tree(seq[:i], max_depth)
        if kind == "interpolated":
            est = phit.InterpolatedEstimator(root, vocab_size=256)
        else:
            est = phit.LongestMatchingPrefixEstimator(root, vocab_size=256)
        assert probs[i] == pytest.approx(est.prob(seq[:i], seq[i]), rel=1e-12)


@pytest.mark.parametrize("counter_kwargs", [
    {},
    {"max_nodes": 60},
    {"prune_threshold": 30, "max_nodes": 200},
])
def test_chunk_size_does_not_change_results(counter_kwargs):
    seq = random_text(2000, seed=2)
    reference = make_model(5, **counter_kwargs).process(seq)
    for chunk in [1, 7, 64, 1000]:
        model = make_model(5, **counter_kwargs)
        probs = []
        for start in range(0, len(seq), chunk):
            probs.extend(model.process(seq[start:start+chunk]))
        assert probs == reference


@pytest.mark.parametrize("counter_kwargs", [
    {},
    {"max_nodes": 60},
    {"prune_threshold": 30, "growth_factor": 1.5, "max_nodes": 300},
    {"prune_threshold": 20},
])
@pytest.mark.parametrize("kind", ["interpolated", "longest"])
def test_probabilities_sum_to_one_over_all_bytes(counter_kwargs, kind):
    seq = random_text(1500, seed=3)
    model = make_model(5, kind, **counter_kwargs)
    for i, symbol in enumerate(seq):
        if i % 37 == 0:
            assert sum(model.next_distribution(range(256))) == pytest.approx(1.0)
        model.update(symbol)
    assert_consistent(model.root)


def test_max_nodes_freezes_the_tree():
    seq = random_text(3000, seed=4)
    model = make_model(6, max_nodes=100)
    model.process(seq)
    assert count_subtree_nodes(model.root) == model.counter.n_nodes == 100
    #every window still passes through the root
    assert model.root.N == len(seq)
    assert any(node.unrepresented for node in iter_nodes(model.root))
    assert_consistent(model.root)


def test_pruning_keeps_open_windows_attached():
    seq = random_text(3000, seed=5)
    counter = phit.SuffixCounter(max_depth=5, prune_threshold=25, growth_factor=1.3)
    for symbol in seq:
        counter.update(symbol)
        nodes = counter.context_nodes()
        for depth, node in enumerate(nodes):
            assert counter.root.walk(list(counter._history)[len(counter._history)-depth:]) is node
    assert counter.n_nodes == count_subtree_nodes(counter.root)
    assert counter.root.N == len(seq)
    assert_consistent(counter.root)


def test_context_nodes_respect_max_context():
    counter = phit.SuffixCounter(max_depth=6)
    for symbol in random_text(500, seed=6):
        counter.update(symbol)
    assert len(counter.context_nodes()) > 2
    assert len(counter.context_nodes(max_context=1)) <= 2
    assert len(counter.context_nodes(max_context=0)) == 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        phit.SuffixCounter(max_depth=0)
    counter = phit.SuffixCounter(max_depth=3)
    with pytest.raises(ValueError):
        phit.StreamingMarkovModel(counter, phit.InterpolatedEstimator(phit.MarkovNode()))
    with pytest.raises(ValueError):
        phit.LongestMatchingPrefixEstimator(phit.MarkovNode(), vocab_size=0)

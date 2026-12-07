import copy
import math
import random

import pytest

import phitoken as phit
from phitoken.markov import (
    _remove_child,
    count_subtree_nodes,
    iter_nodes,
    leaf_removal_costs,
    matching_context_nodes,
    prune_subtree_by_count,
    prune_to_size,
)


def sample_bytes(n, seed=0):
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefgh") for _ in range(rng.randint(1, 6))) for _ in range(40)]
    out = b""
    while len(out) < n:
        out += rng.choice(words) + rng.choice([b" ", b"\n", b"<tag>"])
    return out[:n]


def tree_from(seqs):
    root = phit.MarkovNode()
    for seq in seqs:
        root.update(seq)
    return root


def counted(data, max_depth=4, **counter_args):
    counter = phit.SuffixCounter(max_depth=max_depth, **counter_args)
    for symbol in data:
        counter.update(symbol)
    return counter


def assert_consistent(root):
    for node in iter_nodes(root):
        assert node.children_total() + node.unrepresented == node.continuation_count


def node_paths(root):
    paths = {id(root): ()}
    for node in iter_nodes(root):
        for symbol, child in node.children.items():
            paths[id(child)] = paths[id(node)] + (symbol,)
    return paths


ESTIMATORS = {
    "interp": lambda root, **kw: phit.InterpolatedEstimator(root, vocab_size=256, **kw),
    "interp-shared": lambda root, **kw: phit.InterpolatedEstimator(
        root, vocab_size=256, exclude_children=False, **kw
    ),
    "interp-dirichlet": lambda root, **kw: phit.InterpolatedEstimator(
        root, vocab_size=256, discount=0.0, concentration=0.5, **kw
    ),
    "interp-per-depth": lambda root, **kw: phit.InterpolatedEstimator(
        root, vocab_size=256, discount=[0.5, 0.7, 0.9], concentration=[2.0, 0.5, -0.3], **kw
    ),
    "interp-exclude-late": lambda root, **kw: phit.InterpolatedEstimator(
        root, vocab_size=256, exclude_late_children=True, **kw
    ),
    "longest": lambda root, **kw: phit.LongestMatchingPrefixEstimator(root, vocab_size=256, **kw),
    "longest-exclude-late": lambda root, **kw: phit.LongestMatchingPrefixEstimator(
        root, vocab_size=256, exclude_late_children=True, **kw
    ),
    "longest-shared": lambda root, **kw: phit.LongestMatchingPrefixEstimator(
        root, vocab_size=256, exclude_children=False, **kw
    ),
}


#################
# unrepresented counts only go to symbols without a child


def test_interpolated_exclusion_hand_computed():
    #"a" was followed by "b" 4 times and by something pruned 3 times
    root = tree_from(["ab"]*4 + ["ac"]*3 + ["c"]*4)
    prune_subtree_by_count(root.walk("a"), 4)
    a = root.walk("a")
    assert (a.continuation_count, a.unrepresented, list(a.children)) == (7, 3, ["b"])
    est = phit.InterpolatedEstimator(root, discount=0.5, concentration=1.0, vocab_size=4)
    p_root = {s: est.prob("", s) for s in "abcz"}
    assert sum(p_root.values()) == pytest.approx(1.0)
    covered = p_root["b"]
    shared = 1.0 + 0.5*1
    expected_b = (4 - 0.5 + shared*p_root["b"])/(7 + 1.0)
    other = shared + 3/(1 - covered)
    assert est.prob("a", "b") == pytest.approx(expected_b)
    for s in "acz":
        assert est.prob("a", s) == pytest.approx(other*p_root[s]/8)
    assert sum(est.prob("a", s) for s in "abcz") == pytest.approx(1.0)
    #sharing the unrepresented count with b gives b more and c less
    shared_est = phit.InterpolatedEstimator(
        root, discount=0.5, concentration=1.0, vocab_size=4, exclude_children=False
    )
    assert shared_est.prob("a", "b") > est.prob("a", "b")
    assert shared_est.prob("a", "c") < est.prob("a", "c")


def test_longest_match_exclusion_hand_computed():
    root = tree_from(["ab"]*4 + ["ac"]*3 + ["c"]*4)
    prune_subtree_by_count(root.walk("a"), 4)
    est = phit.LongestMatchingPrefixEstimator(root, smoothing=1.0, vocab_size=4)
    assert est.prob("a", "b") == pytest.approx((4 + 0.25)/8)
    #the 3 unrepresented continuations are shared by the 3 symbols without a child
    assert est.prob("a", "c") == pytest.approx((0.25 + 1.0)/8)
    assert sum(est.prob("a", s) for s in "abcz") == pytest.approx(1.0)


def add_unrepresented(root, path, n):
    """Count n continuations of path which can't get a node, as a full tree
    would."""
    for i in range(len(path) + 1):
        root.walk(path[:i]).N += n
    root.walk(path).unrepresented += n


def test_children_remember_the_unrepresented_count_when_created():
    root = tree_from(["ab"]*4 + ["ac"]*3)
    prune_subtree_by_count(root.walk("a"), 4)
    assert root.walk("ab").prior_unrepresented == 0
    root.update("ac")
    add_unrepresented(root, "a", 2)
    root.update("ad")
    #c was pruned and is back, d is new, either could have been some of the
    #unrepresented continuations counted before they were created
    assert root.walk("ac").prior_unrepresented == 3
    assert root.walk("ad").prior_unrepresented == 5
    assert root.walk("a").prior_unrepresented == 0


@pytest.mark.parametrize("name", ["interp", "longest"])
def test_unrepresented_counts_after_a_child_was_created_are_not_its(name):
    #c was seen 3 times after "a", pruned, seen once more (a new node), then
    #the tree froze and 6 more unrepresented continuations were counted
    root = tree_from(["ab"]*4 + ["ac"]*3 + ["c"]*4)
    prune_subtree_by_count(root.walk("a"), 4)
    root.update("ac")
    add_unrepresented(root, "a", 6)
    a = root.walk("a")
    assert_consistent(root)
    assert (a.continuation_count, a.unrepresented, a.children["c"].prior_unrepresented) == (14, 9, 3)
    if name == "interp":
        est = phit.InterpolatedEstimator(root, discount=0.5, concentration=1.0, vocab_size=4)
        q = {s: est.prob("", s) for s in "abcz"}
        shared = 1.0 + 0.5*2
        #the first 3 could have been c, a or z, the other 6 only a or z
        share_c = 3/(q["a"] + q["c"] + q["z"])
        share_other = share_c + 6/(q["a"] + q["z"])
        assert est.prob("a", "b") == pytest.approx((4 - 0.5 + shared*q["b"])/15)
        assert est.prob("a", "c") == pytest.approx((1 - 0.5 + (shared + share_c)*q["c"])/15)
        assert est.prob("a", "z") == pytest.approx((shared + share_other)*q["z"]/15)
    else:
        est = phit.LongestMatchingPrefixEstimator(root, smoothing=1.0, vocab_size=4)
        assert est.prob("a", "c") == pytest.approx((1 + 0.25 + 1.0)/15)
        assert est.prob("a", "z") == pytest.approx((0.25 + 1.0 + 3.0)/15)
    assert sum(est.prob("a", s) for s in "abcz") == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["interp", "longest"])
def test_late_children_share_the_unrepresented_mass(name):
    #c was seen 3 times after "a", pruned and then seen once more
    root = tree_from(["ab"]*4 + ["ac"]*3 + ["c"]*4)
    prune_subtree_by_count(root.walk("a"), 4)
    root.update("ac")
    a = root.walk("a")
    assert (a.continuation_count, a.unrepresented, a.children["c"].N) == (8, 3, 1)
    if name == "interp":
        est = phit.InterpolatedEstimator(root, discount=0.5, concentration=1.0, vocab_size=4)
        p_root = {s: est.prob("", s) for s in "abcz"}
        shared = 1.0 + 0.5*2
        other = shared + 3/(1 - p_root["b"])
        assert est.prob("a", "b") == pytest.approx((4 - 0.5 + shared*p_root["b"])/9)
        assert est.prob("a", "c") == pytest.approx((1 - 0.5 + other*p_root["c"])/9)
        assert est.prob("a", "z") == pytest.approx(other*p_root["z"]/9)
    else:
        est = phit.LongestMatchingPrefixEstimator(root, smoothing=1.0, vocab_size=4)
        assert est.prob("a", "b") == pytest.approx((4 + 0.25)/9)
        assert est.prob("a", "c") == pytest.approx((1 + 0.25 + 1.0)/9)
        assert est.prob("a", "z") == pytest.approx((0.25 + 1.0)/9)
    assert sum(est.prob("a", s) for s in "abcz") == pytest.approx(1.0)


def test_exclusion_when_every_symbol_has_a_child():
    #no symbol is left to give the unrepresented count to, so it is shared
    root = tree_from(["ab", "ab", "ac", "aa", "a", "b", "c"])
    a = root.walk("a")
    a.children["b"].N -= 1
    a.unrepresented += 1
    for name in ["interp", "longest"]:
        est = phit.InterpolatedEstimator(root, vocab_size=3) if name == "interp" else \
            phit.LongestMatchingPrefixEstimator(root, vocab_size=3)
        assert sum(est.prob("a", s) for s in "abc") == pytest.approx(1.0)


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
def test_distributions_sum_to_one_on_pruned_streams(name):
    data = sample_bytes(4000, seed=3)
    counter = counted(data, max_depth=5, prune_threshold=150, growth_factor=1.5, max_nodes=600)
    assert any(node.unrepresented for node in iter_nodes(counter.root))
    est = ESTIMATORS[name](counter.root)
    for end in range(0, len(data), 97):
        nodes = matching_context_nodes(counter.root, data, end)
        probs = est.probs_from_context_nodes(nodes, range(256))
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-10)
        assert probs[data[end]] == est.prob_from_context_nodes(nodes, data[end])


#################
# removal costs


def brute_force_cost(root, estimator_factory, parent, symbol, paths, max_context=None):
    path = paths[id(parent)]
    nodes = matching_context_nodes(root, path, len(path), max_context)
    if nodes[-1] is not parent:
        return 0.0
    before = estimator_factory(root).probs_from_context_nodes(nodes, range(256))
    copied = copy.deepcopy(root)
    _remove_child(copied.walk(path), symbol)
    after_nodes = matching_context_nodes(copied, path, len(path), max_context)
    after = estimator_factory(copied).probs_from_context_nodes(after_nodes, range(256))
    kl = math.fsum(p*math.log(p/q) for p, q in zip(before, after))
    return parent.continuation_count*kl/math.log(2)


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
@pytest.mark.parametrize("max_context", [None, 2])
def test_removal_costs_match_brute_force(name, max_context):
    data = sample_bytes(2500, seed=5)
    counter = counted(data, max_depth=5, prune_threshold=200, growth_factor=1.3, max_nodes=700)
    root = counter.root
    #make the nodes ending in "a" unusable as contexts by removing the
    #children of "a"
    for symbol in list(root.walk(b"a").children):
        _remove_child(root.walk(b"a"), symbol)
    factory = lambda r: ESTIMATORS[name](r, max_context=max_context)
    costs = leaf_removal_costs(root, factory(root))
    #late children (created after their parent lost some) are among them
    assert any(parent.children[s].prior_unrepresented for _, parent, s in costs)
    assert any(
        not parent.children[s].prior_unrepresented
        and any(c.prior_unrepresented for c in parent.children.values())
        for _, parent, s in costs
    )
    #and late children created after more unrepresented counts piled up
    assert any(
        0 < parent.children[s].prior_unrepresented < parent.unrepresented for _, parent, s in costs
    )
    paths = node_paths(root)
    leaves = [n for n in iter_nodes(root) if (n is not root) and not n.children]
    assert len(costs) == len(leaves)
    n_zero = 0
    for cost, parent, symbol in costs:
        assert not parent.children[symbol].children
        expected = brute_force_cost(root, factory, parent, symbol, paths, max_context)
        assert cost == pytest.approx(expected, rel=1e-6, abs=1e-9)
        n_zero += expected == 0.0
    #both used and unused contexts were checked
    assert 0 < n_zero < len(costs)


def test_removal_cost_prefers_leaves_the_shorter_context_already_predicts():
    #after "x" comes "a" (common everywhere) or "q" (rare everywhere), 3 times each
    root = tree_from(["xa"]*3 + ["xq"]*3 + ["a"]*40 + ["b"]*40 + ["q"])
    est = phit.InterpolatedEstimator(root, vocab_size=4)
    costs = {(id(parent), symbol): cost for cost, parent, symbol in leaf_removal_costs(root, est)}
    x = root.walk("x")
    assert costs[(id(x), "a")] < costs[(id(x), "q")]


#################
# EntropyPruner and when_full


def test_entropy_pruner_removes_the_cheapest_leaves():
    counter = counted(sample_bytes(3000, seed=7), max_depth=4)
    root = counter.root
    est = phit.InterpolatedEstimator(root, vocab_size=256)
    costs = leaf_removal_costs(root, est)
    n_nodes = count_subtree_nodes(root)
    n_remove = len(costs)//3
    cheapest = sorted(costs, key=lambda entry: entry[0])
    threshold = cheapest[n_remove - 1][0]
    kept_expected = {(id(p), s) for c, p, s in cheapest[n_remove:]}
    total_before = root.N
    removed = phit.EntropyPruner(est)(root, n_nodes - n_remove)
    assert removed == n_remove
    assert count_subtree_nodes(root) == n_nodes - n_remove
    remaining = {(id(p), s) for p in iter_nodes(root) for s in p.children}
    #everything strictly more expensive than the threshold was kept
    assert all(key in remaining for key in kept_expected if
               dict(((id(p), s), c) for c, p, s in costs)[key] > threshold)
    assert root.N == total_before
    assert_consistent(root)


def test_entropy_pruner_repeats_when_there_are_too_few_leaves():
    counter = counted(sample_bytes(2000, seed=8), max_depth=6)
    est = phit.InterpolatedEstimator(counter.root, vocab_size=256)
    n_leaves = len(leaf_removal_costs(counter.root, est))
    n_nodes = count_subtree_nodes(counter.root)
    target = n_nodes - n_leaves - 10
    assert phit.EntropyPruner(est)(counter.root, target) == n_nodes - target
    assert count_subtree_nodes(counter.root) == target
    assert_consistent(counter.root)


def test_entropy_pruner_needs_the_estimator_on_the_same_tree():
    est = phit.InterpolatedEstimator(phit.MarkovNode())
    with pytest.raises(ValueError):
        phit.EntropyPruner(est)(phit.MarkovNode(), 10)


def stream_model(max_depth=5, pruner="entropy", **counter_args):
    counter = phit.SuffixCounter(max_depth=max_depth, **counter_args)
    est = phit.InterpolatedEstimator(counter.root, vocab_size=256)
    return phit.StreamingMarkovModel(
        counter, est, pruner=phit.EntropyPruner(est) if pruner == "entropy" else None
    )


@pytest.mark.parametrize("pruner", ["entropy", "count"])
def test_when_full_prune_keeps_learning(pruner):
    data = sample_bytes(6000, seed=9)
    model = stream_model(pruner=pruner, max_nodes=400, when_full="prune", full_prune_fraction=0.25)
    sizes = []
    for i in range(0, len(data), 500):
        model.process(data[i:i + 500])
        sizes.append(model.counter.n_nodes)
        assert model.counter.n_nodes == count_subtree_nodes(model.root) <= 400
        assert_consistent(model.root)
        assert math.fsum(model.next_distribution(range(256))) == pytest.approx(1.0, abs=1e-10)
    #the tree went below the cap after pruning and grew again
    assert min(sizes[3:]) < 400 and len(set(sizes[3:])) > 1


def test_streaming_with_entropy_pruning_is_chunk_invariant():
    data = sample_bytes(5000, seed=10)
    results = []
    for chunk in [1, 333, 5000]:
        model = stream_model(prune_threshold=100, growth_factor=1.5, max_nodes=500, when_full="prune")
        probs = []
        for i in range(0, len(data), chunk):
            probs.extend(model.process(data[i:i + chunk]))
        results.append(probs)
    assert results[0] == results[1] == results[2]


def test_pruning_below_the_internal_nodes_keeps_valuable_deep_leaves():
    #a frequent string and lots of rare ones, pruned to fewer nodes than the
    #tree has internal nodes, so nodes have to go whole branches at a time.
    #The leaves of the frequent string must outlast the rare branches.
    rng = random.Random(12)
    data = b""
    while len(data) < 6000:
        data += b"<page>" if rng.random() < 0.5 else bytes(rng.randrange(97, 123) for _ in range(3))
    counter = counted(data, max_depth=5)
    est = phit.InterpolatedEstimator(counter.root, vocab_size=256)
    n_leaves = len(leaf_removal_costs(counter.root, est))
    n_internal = count_subtree_nodes(counter.root) - n_leaves
    phit.EntropyPruner(est)(counter.root, n_internal//2)
    assert count_subtree_nodes(counter.root) == n_internal//2
    assert counter.root.walk(b"<page") is not None
    assert_consistent(counter.root)


def test_model_with_entropy_pruner():
    root = phit.MarkovNode()
    est = phit.InterpolatedEstimator(root)
    model = phit.MarkovModel(
        root, subsequence_sampler=phit.SlidingWindowSampler(width=4), probability_estimator=est,
        prune_threshold=30, max_nodes=60, when_full="prune", pruner=phit.EntropyPruner(est),
    )
    model.update("the quick brown fox jumps over the lazy dog "*5)
    assert model.n_nodes == count_subtree_nodes(root) <= 60
    assert_consistent(root)


def test_bad_when_full_arguments():
    with pytest.raises(ValueError):
        phit.SuffixCounter(3, max_nodes=10, when_full="explode")
    with pytest.raises(ValueError):
        phit.SuffixCounter(3, max_nodes=10, when_full="prune", full_prune_fraction=1.0)

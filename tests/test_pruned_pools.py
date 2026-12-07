"""The symbols of unrepresented continuations kept in shared pools."""
import math

import pytest

import phitoken as phit
from phitoken.markov import iter_nodes, matching_context_nodes, prune_to_size

from test_entropy_pruning import assert_consistent, counted, sample_bytes


def pooled_estimator(root, pools, **kw):
    return phit.InterpolatedEstimator(root, vocab_size=256, exclude_children=False, pools=pools, **kw)


def node_paths(root):
    out = [((), root)]
    for path, node in out:
        out.extend((path + (s,), child) for s, child in node.children.items())
    return out


def assert_pools_match(root, pools):
    """Every node with an unrepresented count has the pool of its depth and
    path suffix, holding at least that many counts."""
    for path, node in node_paths(root):
        if node.unrepresented:
            suffix = path[len(path) - min(len(path), pools.context):]
            assert node.pool == pools.pool_index(len(path), suffix)
            assert pools.totals[node.pool] >= node.unrepresented
            assert sum(pools.counts[node.pool].values()) == pools.totals[node.pool]


def test_pruned_symbols_go_to_the_parents_pool():
    root = phit.MarkovNode()
    for seq in ["ab", "ab", "ab", "ac", "ad", "ad"]:
        root.update(seq)
    pools = phit.PrunedPools(n_pools=2**10, context=1)
    prune_to_size(root, 4, pools=pools)
    a = root.walk("a")
    assert list(a.children) == ["b", "d"] and a.unrepresented == 1
    assert pools.counts[a.pool] == {"c": 1}
    assert a.pool == pools.pool_index(1, ("a",))
    #a pool of its own gives back exactly what was pruned:
    #p(c | a) = (0 + w*p_lower(c) + u*1)/(C + alpha)
    est = pooled_estimator(root, pools, discount=0.5, concentration=1.0)
    lower = est.prob("", "c")
    assert est.prob("a", "c") == pytest.approx(((1.0 + 0.5*2)*lower + 1.0)/(6 + 1.0))
    assert est.prob("a", "b") == pytest.approx((3 - 0.5 + 2.0*est.prob("", "b"))/7.0)
    #with a pool discount, part of the unrepresented count goes to the
    #shorter context instead
    est = pooled_estimator(root, pools, discount=0.5, concentration=1.0, pool_discount=0.25)
    assert est.prob("a", "c") == pytest.approx(((1.0 + 0.5*2 + 0.25)*lower + 0.75)/(6 + 1.0))
    assert est.prob("a", "b") == pytest.approx((3 - 0.5 + 2.25*est.prob("", "b"))/7.0)
    #all of it gives the same as sharing it without pools
    est = pooled_estimator(root, pools, discount=0.5, concentration=1.0, pool_discount=1.0)
    shared = phit.InterpolatedEstimator(root, vocab_size=256, discount=0.5, exclude_children=False)
    for s in "abcd":
        assert est.prob("a", s) == pytest.approx(shared.prob("a", s))


@pytest.mark.parametrize("n_pools,context", [(1, 0), (8, 0), (64, 1), (2**12, 2), (2**12, 10)])
@pytest.mark.parametrize("when_full", ["freeze", "prune"])
def test_streams_with_pools_stay_normalized(n_pools, context, when_full):
    data = sample_bytes(4000, seed=3)
    pools = phit.PrunedPools(n_pools, context)
    counter = counted(data, max_depth=5, prune_threshold=150, growth_factor=1.5, max_nodes=600,
                      when_full=when_full, pools=pools)
    assert any(node.unrepresented for node in iter_nodes(counter.root))
    assert_consistent(counter.root)
    assert_pools_match(counter.root, pools)
    est = pooled_estimator(counter.root, pools, discount=[0.5, 0.3], concentration=[2.0, 0.5],
                           pool_discount=[0.2, 0.6])
    for end in range(0, len(data), 97):
        nodes = matching_context_nodes(counter.root, data, end)
        probs = est.probs_from_context_nodes(nodes, range(256))
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-10)
        assert probs[data[end]] == est.prob_from_context_nodes(nodes, data[end])
    assert est.calc_probs(data[:500]) == [est.symbol_prob(nodes, s) for nodes, s in zip(
        (matching_context_nodes(counter.root, data, i) for i in range(500)), data[:500])]


def test_batch_model_with_pools_stays_normalized():
    data = sample_bytes(5000, seed=4)
    root = phit.MarkovNode()
    pools = phit.PrunedPools(256, 1)
    model = phit.MarkovModel(
        root, subsequence_sampler=phit.SlidingWindowSampler(width=5), pools=pools,
        probability_estimator=pooled_estimator(root, pools),
        prune_threshold=200, max_nodes=800,
    )
    model.train(data)
    assert model.stats()["pools"] > 0 and model.stats()["pool_entries"] > 0
    assert_consistent(root)
    assert_pools_match(root, pools)
    for end in range(1, len(data), 101):
        assert math.fsum(model.distribution(data, end, range(256))) == pytest.approx(1.0, abs=1e-10)


def test_unrepresented_counts_without_a_pool_are_shared():
    root = phit.MarkovNode()
    for seq in ["ab", "ab", "ac"]:
        root.update(seq)
    root.walk("a").children.pop("c")
    root.walk("a").unrepresented += 1
    est = pooled_estimator(root, phit.PrunedPools())
    shared = phit.InterpolatedEstimator(root, vocab_size=256, exclude_children=False)
    for s in "abc":
        assert est.prob("a", s) == shared.prob("a", s)


def test_pools_need_exclusion_off_and_no_entropy_pruning():
    root = phit.MarkovNode()
    with pytest.raises(ValueError):
        phit.InterpolatedEstimator(root, pools=phit.PrunedPools())
    est = pooled_estimator(root, phit.PrunedPools())
    with pytest.raises(NotImplementedError):
        phit.EntropyPruner(est)(root, 1)


#################
# admission: contexts only get children once they have been seen enough


@pytest.mark.parametrize("min_count", [2, 3])
@pytest.mark.parametrize("with_pools", [False, True])
def test_admission_in_the_suffix_counter(min_count, with_pools):
    data = sample_bytes(4000, seed=6)
    pools = phit.PrunedPools(256, 2) if with_pools else None
    full = counted(data, max_depth=5)
    gated = counted(data, max_depth=5, min_count_to_extend=min_count, pools=pools)
    assert gated.root.N == full.root.N == len(data)
    assert gated.n_nodes == len(list(iter_nodes(gated.root))) < full.n_nodes
    assert_consistent(gated.root)
    for path, node in node_paths(gated.root):
        if path and node.children:
            assert node.N >= min_count
        #occurrences before a node was created went to its parent's
        #unrepresented count
        assert node.N <= full.root.walk(path).N
    est = pooled_estimator(gated.root, pools) if with_pools else phit.InterpolatedEstimator(gated.root, vocab_size=256)
    if with_pools:
        assert_pools_match(gated.root, pools)
    for end in range(0, len(data), 131):
        probs = est.probs_from_context_nodes(matching_context_nodes(gated.root, data, end), range(256))
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-10)


def test_admission_in_the_batch_model():
    data = sample_bytes(3000, seed=7)
    root = phit.MarkovNode()
    pools = phit.PrunedPools(256, 1)
    model = phit.MarkovModel(
        root, subsequence_sampler=phit.SlidingWindowSampler(width=5), pools=pools,
        probability_estimator=pooled_estimator(root, pools), min_count_to_extend=2,
    )
    model.train(data)
    assert_consistent(root)
    assert_pools_match(root, pools)
    assert all(node.N >= 2 for path, node in node_paths(root) if path and node.children)
    with pytest.raises(ValueError):
        phit.SuffixCounter(3, min_count_to_extend=0)


@pytest.mark.parametrize("min_count", [2, 3])
def test_admission_pools_hold_exactly_the_refused_continuations(min_count):
    data = sample_bytes(4000, seed=9)
    pools = phit.PrunedPools(256, 2, admission="hashed")
    counter = counted(data, max_depth=5, min_count_to_extend=min_count, pools=pools)
    #no pruning, so every refused continuation is still in a live node
    assert sum(pools.n_refused(node, len(path)) for path, node in node_paths(counter.root)) == \
        sum(pools.admission_totals) > 0
    #with min_count_to_extend 1 nothing is refused, so nothing changes
    plain, gated = phit.PrunedPools(256, 2), phit.PrunedPools(256, 2, admission="global")
    a = counted(data, max_depth=5, max_nodes=500, pools=plain)
    b = counted(data, max_depth=5, max_nodes=500, pools=gated)
    assert sum(gated.admission_totals) == 0
    est_a, est_b = pooled_estimator(a.root, plain), pooled_estimator(b.root, gated)
    for end in range(0, len(data), 211):
        assert est_a.prob_from_context_nodes(matching_context_nodes(a.root, data, end), data[end]) == \
            est_b.prob_from_context_nodes(matching_context_nodes(b.root, data, end), data[end])


@pytest.mark.parametrize("admission", ["global", "hashed"])
@pytest.mark.parametrize("when_full", ["freeze", "prune"])
@pytest.mark.parametrize("min_count", [2, 3])
def test_streams_with_admission_pools_stay_normalized(admission, when_full, min_count):
    data = sample_bytes(4000, seed=10)
    pools = phit.PrunedPools(64, 1, admission=admission)
    counter = counted(data, max_depth=5, prune_threshold=150, growth_factor=1.5, max_nodes=600,
                      when_full=when_full, pools=pools, min_count_to_extend=min_count)
    assert_consistent(counter.root)
    assert pools.stats()["admission_pool_entries"] > 0
    est = pooled_estimator(counter.root, pools, discount=0.5, concentration=1.0, pool_discount=0.3)
    for end in range(0, len(data), 97):
        nodes = matching_context_nodes(counter.root, data, end)
        probs = est.probs_from_context_nodes(nodes, range(256))
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-10)
        assert probs[data[end]] == pytest.approx(est.prob_from_context_nodes(nodes, data[end]), rel=1e-12)


def test_batch_model_with_admission_pools_stays_normalized():
    data = sample_bytes(3000, seed=11)
    root = phit.MarkovNode()
    pools = phit.PrunedPools(256, 1, admission="hashed")
    model = phit.MarkovModel(
        root, subsequence_sampler=phit.SlidingWindowSampler(width=5), pools=pools,
        probability_estimator=pooled_estimator(root, pools), min_count_to_extend=2,
        prune_threshold=200, max_nodes=800,
    )
    model.train(data)
    assert pools.min_count_to_extend == 2 and model.stats()["admission_pool_entries"] > 0
    for end in range(1, len(data), 101):
        assert math.fsum(model.distribution(data, end, range(256))) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ValueError):
        phit.PrunedPools(admission="per-node")


#################
# pool cost pruning


def test_pool_cost_pruner_keeps_what_the_pool_cant_reconstruct():
    root = phit.MarkovNode()
    for seq in ["xa", "xb", "ya", "yc", "yc"]:
        root.update(seq)
    #x and y share the one pool, which has seen lots of a and no b or c
    pools = phit.PrunedPools(n_pools=1, context=0)
    pools.counts[0], pools.totals[0] = {"a": 50}, 50
    costs = {(node is root.walk("x"), symbol): cost for cost, _, _, node, _, _, symbol in
             phit.PoolCostPruner.leaf_costs(root, pools)}
    assert costs[(True, "a")] == costs[(False, "a")] == 0.0
    assert costs[(True, "b")] > 0 and costs[(False, "c")] > costs[(True, "b")]
    phit.PoolCostPruner()(root, 5, pools=pools)
    assert sorted(root.walk("x").children) == ["b"] and sorted(root.walk("y").children) == ["c"]
    assert pools.counts[0] == {"a": 52}


def test_pool_cost_pruning_on_a_stream():
    data = sample_bytes(6000, seed=8)
    pools = phit.PrunedPools(2**10, 2)
    counter = phit.SuffixCounter(max_depth=5, max_nodes=500, prune_threshold=100, when_full="prune",
                                 pools=pools)
    est = pooled_estimator(counter.root, pools)
    model = phit.StreamingMarkovModel(counter, est, pruner=phit.PoolCostPruner())
    for i in range(0, len(data), 500):
        model.process(data[i:i + 500])
        assert counter.n_nodes == len(list(iter_nodes(counter.root))) <= 500
        assert_consistent(counter.root)
        assert_pools_match(counter.root, pools)
        assert math.fsum(model.next_distribution(range(256))) == pytest.approx(1.0, abs=1e-10)
    #pruning down past the leaves takes several rounds
    assert phit.PoolCostPruner()(counter.root, 20, pools=pools) == counter.n_nodes - 20
    with pytest.raises(ValueError):
        phit.PoolCostPruner()(counter.root, 10)

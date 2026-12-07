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

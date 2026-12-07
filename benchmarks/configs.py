"""Named model specs. The label is only a convenience, records store the
full resolved spec, so labels can be added freely but an existing label
should not be changed to mean a different model.
"""


ENTROPY_PRUNER = {"class": "phitoken.markov.EntropyPruner", "args": {"estimator": {"ref": "estimator"}}}


def pools_spec(n_pools, context, admission=None):
    args = {"n_pools": n_pools, "context": context}
    if admission is not None:
        args["admission"] = admission
    return {"class": "phitoken.markov.PrunedPools", "args": args}


def interpolated(order, discount=0.75, concentration=1.0, exclude_children=True,
                 exclude_late_children=False, pruner=None, pools=None, **counter_args):
    """A streaming Markov model with order symbols of context and the
    interpolated estimator. pruner is None (prune_to_size) or a spec, e.g.
    ENTROPY_PRUNER. pools is None or (n_pools, context[, admission]), which gives the
    unrepresented counts out by PrunedPools instead of exclusion."""
    if pools is not None:
        counter_args["pools"] = pools_spec(*pools)
        exclude_children = False
    spec = {
        "class": "phitoken.markov.StreamingMarkovModel",
        "args": {
            "counter": {
                "class": "phitoken.markov.SuffixCounter",
                "args": dict(max_depth=order + 1, **counter_args),
            },
            "estimator": {
                "class": "phitoken.markov.InterpolatedEstimator",
                "args": {
                    "root": {"ref": "counter.root"},
                    "discount": discount,
                    "concentration": concentration,
                    "vocab_size": 256,
                    "exclude_children": exclude_children,
                    "exclude_late_children": exclude_late_children,
                },
            },
        },
    }
    if pools is not None:
        spec["args"]["estimator"]["args"]["pools"] = {"ref": "counter.pools"}
    if pruner is not None:
        spec["args"]["pruner"] = pruner
    return spec


def longest_match(order, smoothing=1.0, **counter_args):
    return {
        "class": "phitoken.markov.StreamingMarkovModel",
        "args": {
            "counter": {
                "class": "phitoken.markov.SuffixCounter",
                "args": dict(max_depth=order + 1, **counter_args),
            },
            "estimator": {
                "class": "phitoken.markov.LongestMatchingPrefixEstimator",
                "args": {
                    "root": {"ref": "counter.root"},
                    "smoothing": smoothing,
                    "vocab_size": 256,
                },
            },
        },
    }


def batch_interpolated(order, sampler="sliding", discount=0.75, concentration=1.0, pools=None, **model_args):
    """A MarkovModel (train once, then predict without learning, the
    train-test protocol only) with order symbols of context and the
    interpolated estimator. sampler "sliding" counts every n-gram up to
    order + 1 symbols, the same tree as the streaming models, "novel" only
    extends a counted subsequence until it reaches a new node (each adds at
    most one node), with an LZ78 style parse that doesn't overlap. pools as
    for interpolated."""
    if sampler == "sliding":
        sampler_spec = {"class": "phitoken.markov.SlidingWindowSampler", "args": {"width": order + 1}}
    elif sampler == "novel":
        sampler_spec = {
            "class": "phitoken.markov.NovelSubsequenceSampler",
            "args": {"root": {"ref": "root"}, "max_width": order + 1},
        }
    else:
        raise ValueError("unknown sampler {!r}".format(sampler))
    estimator_args = {
        "root": {"ref": "root"},
        "discount": discount,
        "concentration": concentration,
        "vocab_size": 256,
        "max_context": order,
    }
    if pools is not None:
        model_args["pools"] = pools_spec(*pools)
        estimator_args.update(pools={"ref": "pools"}, exclude_children=False)
    return {
        "class": "phitoken.markov.MarkovModel",
        "args": dict(
            root={"class": "phitoken.markov.MarkovNode"},
            subsequence_sampler=sampler_spec,
            probability_estimator={"class": "phitoken.markov.InterpolatedEstimator", "args": estimator_args},
            **model_args,
        ),
    }


CAP_1M = dict(prune_threshold=2**16, growth_factor=2.0, max_nodes=2**20)
#prune a quarter of the tree every time it fills up, instead of freezing
REFILL = dict(when_full="prune", full_prune_fraction=0.25)

CONFIGS = {
    "order0-kt": {"class": "benchmarks.models.AdaptiveOrder0", "args": {"alpha": 0.5}},
    "interp-o2": interpolated(2),
    "interp-o3": interpolated(3),
    "interp-o4": interpolated(4),
    "interp-o6": interpolated(6),
    "interp-o8": interpolated(8),
    #Tuned parameters go in the configs (and labels), not the defaults, since
    #the best values depend on the order, the data, its length and the size
    #limit. This is the best of a discount x concentration grid for uncapped
    #order 6 on enwik9[0:1MiB], confirmed on enwik9[0:8MiB].
    "interp-o6-d0.3-c16": interpolated(6, discount=0.3, concentration=16.0),
    "interp-o4-cap1M": interpolated(4, **CAP_1M),
    "interp-o6-cap1M": interpolated(6, **CAP_1M),
    "interp-o8-cap1M": interpolated(8, **CAP_1M),
    #unrepresented counts shared by every symbol, as before exclusion
    "interp-o6-cap1M-shared": interpolated(6, exclude_children=False, **CAP_1M),
    "interp-o6-cap1M-refill": interpolated(6, **CAP_1M, **REFILL),
    "interp-o6-cap1M-refill-exclude-late": interpolated(6, exclude_late_children=True, **CAP_1M, **REFILL),
    "interp-o6-cap1M-entropy": interpolated(6, pruner=ENTROPY_PRUNER, **CAP_1M),
    "interp-o6-cap1M-entropy-refill": interpolated(6, pruner=ENTROPY_PRUNER, **CAP_1M, **REFILL),
    "interp-o8-cap1M-refill": interpolated(8, **CAP_1M, **REFILL),
    "interp-o8-cap1M-entropy": interpolated(8, pruner=ENTROPY_PRUNER, **CAP_1M),
    "interp-o8-cap1M-entropy-refill": interpolated(8, pruner=ENTROPY_PRUNER, **CAP_1M, **REFILL),
    #unrepresented counts given out by 2**16 pruned symbol pools keyed by
    #depth and the last 2 symbols, tuned on a tree trained on
    #enwik9[0:8MiB] and tested on the next 1MiB (train-test)
    "interp-o6-cap1M-refill-pools64k-j2-d0.6-c24": interpolated(
        6, discount=0.6, concentration=24.0, pools=(2**16, 2), **CAP_1M, **REFILL
    ),
    #the same with admission, a context only gets a new child once it has
    #been seen twice (about 3x faster training, the same bits/byte on
    #enwik9[0:8MiB] train-test, where its estimator tuning agreed)
    "interp-o6-cap1M-refill-pools64k-j2-admit2-d0.6-c24": interpolated(
        6, discount=0.6, concentration=24.0, pools=(2**16, 2), min_count_to_extend=2, **CAP_1M, **REFILL
    ),
    #the continuations refused by admission in one global pool of their own
    #instead of the hashed pools (2.1526 vs 2.1691 bits/byte on
    #enwik9[0:8MiB] train-test, the same tuned estimator parameters)
    "interp-o6-cap1M-refill-pools64k-j2-admit2-global-d0.6-c24": interpolated(
        6, discount=0.6, concentration=24.0, pools=(2**16, 2, "global"), min_count_to_extend=2,
        **CAP_1M, **REFILL
    ),
    "longest-o4": longest_match(4),
    #train-test protocol only (python -m benchmarks run ... --train-length ...)
    "batch-sliding-o6-d0.3-c16": batch_interpolated(6, "sliding", discount=0.3, concentration=16.0),
    "batch-novel-o6-d0.3-c16": batch_interpolated(6, "novel", discount=0.3, concentration=16.0),
}

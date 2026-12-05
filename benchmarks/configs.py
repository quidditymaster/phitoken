"""Named model specs. The label is only a convenience, records store the
full resolved spec, so labels can be added freely but an existing label
should not be changed to mean a different model.
"""


ENTROPY_PRUNER = {"class": "phitoken.markov.EntropyPruner", "args": {"estimator": {"ref": "estimator"}}}


def interpolated(order, discount=0.75, concentration=1.0, exclude_children=True,
                 exclude_late_children=False, pruner=None, **counter_args):
    """A streaming Markov model with order symbols of context and the
    interpolated estimator. pruner is None (prune_to_size) or a spec, e.g.
    ENTROPY_PRUNER."""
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
    "longest-o4": longest_match(4),
}

"""Reference models which only exist for benchmarking.

A benchmarked model needs

    process(seq)               predict each symbol, then learn it, returning
                               the probabilities given to the symbols
    next_distribution(symbols) the probabilities of each of symbols being the
                               next symbol, without learning anything
    stats()                    a dict of numbers worth recording, e.g. nodes

phitoken.StreamingMarkovModel has all three.
"""


class AdaptiveOrder0(object):
    """Byte frequencies with additive smoothing, alpha=0.5 is the
    Krichevsky-Trofimov estimator."""

    def __init__(self, alpha=0.5, vocab_size=256):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.vocab_size = vocab_size
        self.counts = [0]*vocab_size
        self.total = 0

    def process(self, seq):
        counts = self.counts
        alpha = self.alpha
        denominator_offset = alpha*self.vocab_size
        probs = []
        for symbol in seq:
            probs.append((counts[symbol] + alpha)/(self.total + denominator_offset))
            counts[symbol] += 1
            self.total += 1
        return probs

    def next_distribution(self, symbols):
        denominator = self.total + self.alpha*self.vocab_size
        return [(self.counts[s] + self.alpha)/denominator for s in symbols]

    def stats(self):
        return {"nodes": None}

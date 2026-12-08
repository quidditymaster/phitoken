"""Markov count trees and models built on top of them.

  MarkovNode           the count tree itself, a visit count N and children.
  subsequence samplers decide which subsequences of an input get counted.
  probability estimators turn the counts in a tree into probabilities,
                       LongestMatchingPrefixEstimator uses the single longest
                       matching context, InterpolatedEstimator mixes all of
                       the matching context lengths.
  pruners              CountPruner, EntropyPruner and PoolCostPruner choose
                       which leaves to remove when a tree has to shrink.
  MarkovModel          ties a root, a sampler and an estimator together.
  SuffixCounter        counts the n-grams of a stream one symbol at a time.
  StreamingMarkovModel predicts each symbol of a stream, then counts it.

Several MarkovModels (or estimators) can share the same root, so different
estimation algorithms can be compared without refitting the tree.

    root = MarkovNode()
    model = MarkovModel(root)
    for doc in corpus:
        model.update(doc)

    other_model = MarkovModel(
        root,
        probability_estimator=LongestMatchingPrefixEstimator(root, smoothing=0.1),
    )
"""
import collections
import heapq
import math


class MarkovNode(object):
    """A node of a count tree.

    N is the number of counted subsequences which passed through this node,
    terminal_count is the number of them which ended at this node and
    children maps the next symbol to the child node. N - terminal_count is
    the number of observed continuations of this node.

    unrepresented is the number of observed continuations which have no
    child node, either because the node for them was pruned away or because
    it could not be created when the tree was full. Every node satisfies

        children_total() + unrepresented == continuation_count

    so no observed counts are ever lost, they are only moved from a child
    into the unrepresented count of its parent.

    prior_unrepresented is the unrepresented count of the parent when this
    node was created. Those continuations may have included earlier
    occurrences of this node's symbol (e.g. if a node for it was pruned and
    is now created again), but every later occurrence is counted in this
    node's N, so the estimators know that none of the parent's later
    unrepresented continuations were this symbol.

    pool is the index of the node's pool in a PrunedPools, which keeps the
    symbols of its unrepresented continuations (shared with other nodes),
    or None if it hasn't been given one.

    Subclasses which keep more statistics should declare their own __slots__
    and override update.
    """
    __slots__ = ("N", "terminal_count", "unrepresented", "children", "prior_unrepresented", "pool")

    def __init__(self, N=0, terminal_count=0, unrepresented=0):
        self.N = N
        self.terminal_count = terminal_count
        self.unrepresented = unrepresented
        self.children = {}
        self.prior_unrepresented = 0
        self.pool = None

    def make_child(self):
        """A new child node. Children should only be created with this."""
        child = type(self)()
        child.prior_unrepresented = self.unrepresented
        return child

    def walk(self, seq):
        """Return the node reached by following seq from this node, or None
        if that path is not in the tree."""
        node = self
        for symbol in seq:
            node = node.children.get(symbol)
            if node is None:
                return None
        return node

    def update(self, seq, max_new_nodes=None, pools=None, min_count_to_extend=1):
        """Count one occurrence of seq starting from this node, incrementing
        N for this node and every node along the path and terminal_count for
        the node at the end of it.

        If following seq would need more than max_new_nodes new nodes, or a
        new child of a node (other than this one) whose N, this occurrence
        included, is below min_count_to_extend, the path stops at that node
        and the continuation out of it is counted in its unrepresented count
        instead (and its symbol in pools, if given, with this node taken as
        the root). The rest of seq is not counted.

        Returns the number of newly created nodes."""
        n_created = 0
        node = self
        node.N += 1
        for i, symbol in enumerate(seq):
            child = node.children.get(symbol)
            if child is None:
                refused = i and node.N < min_count_to_extend
                if refused or ((max_new_nodes is not None) and n_created >= max_new_nodes):
                    node.unrepresented += 1
                    if pools is not None:
                        pools.add(node, i, seq[max(0, i - pools.context):i], symbol, 1, refused)
                    return n_created
                child = node.make_child()
                node.children[symbol] = child
                n_created += 1
            child.N += 1
            node = child
        node.terminal_count += 1
        return n_created

    @property
    def continuation_count(self):
        return self.N - self.terminal_count

    def children_total(self):
        return sum(child.N for child in self.children.values())

    def __repr__(self):
        return "{}(N={}, terminal_count={}, unrepresented={}, n_children={})".format(
            type(self).__name__, self.N, self.terminal_count, self.unrepresented, len(self.children)
        )


def iter_nodes(subtree_root):
    """Iterate over every node in the tree below and including root."""
    stack = [subtree_root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.children.values())


def count_subtree_nodes(root):
    return sum(1 for _ in iter_nodes(root))


#################
# pruned symbol pools


class PrunedPools(object):
    """Distributions of the symbols of unrepresented continuations (pruned
    children, or continuations which couldn't get a node), each shared by
    many nodes, so the estimators know which symbols a node's unrepresented
    count was made of without keeping them per node.

    A node is given a pool the first time it gets an unrepresented count,
    by a hash of its depth and the last `context` symbols of its path, so
    the nodes sharing a pool are contexts of the same length which agree on
    their most recent symbols (with n_pools=1 every node shares one global
    pool, with context=0 there is one pool per depth, up to collisions).
    The symbols of all of its unrepresented counts are added to that pool.

    counts[i] is {symbol: count} for pool i (None while empty) and totals[i]
    the sum of its counts. Every node with an unrepresented count from the
    pruning functions or counters given these pools has a nonempty pool.

    With admission set, the continuations refused a node by
    min_count_to_extend (those out of a node whose N was below it, at most
    min_count_to_extend - 1 per node) go to separate admission pools
    instead, admission_counts and admission_totals: one global pool
    ("global"), or one for each of the n_pools ("hashed", indexed like the
    other pools). The counter sets min_count_to_extend here, so the
    estimators know how many of a node's unrepresented counts are in them.
    """

    def __init__(self, n_pools=2**14, context=2, admission=None):
        """
        n_pools: int
          the number of pools the nodes are hashed into.
        context: int
          the number of most recent symbols of a node's path (along with its
          depth) which decide its pool.
        admission: None, "global" or "hashed"
          keep the continuations refused by min_count_to_extend in their own
          pools, see above.
        """
        if n_pools < 1:
            raise ValueError("n_pools must be at least 1")
        if context < 0:
            raise ValueError("context must be at least 0")
        self.n_pools = n_pools
        self.context = context
        self.counts = [None]*n_pools
        self.totals = [0]*n_pools
        if admission not in (None, "global", "hashed"):
            raise ValueError("admission must be None, 'global' or 'hashed'")
        self.admission = admission
        n_admission = 0 if admission is None else (1 if admission == "global" else n_pools)
        self.admission_counts = [None]*n_admission
        self.admission_totals = [0]*n_admission
        self.min_count_to_extend = 1

    def pool_index(self, depth, suffix):
        """The pool of a node of the given depth whose path ends with suffix
        (its last min(depth, context) symbols)."""
        if self.n_pools == 1:
            return 0
        #ints and tuples of them hash the same in every process
        return hash((depth,) + tuple(suffix)) % self.n_pools

    def set_min_count_to_extend(self, min_count_to_extend):
        """Called by the counter filling these pools."""
        self.min_count_to_extend = min_count_to_extend

    def add(self, node, depth, suffix, symbol, count, refused=False):
        """Count count unrepresented continuations of node (of the given
        depth, with path ending in suffix) as symbol. refused: they were
        refused a node by min_count_to_extend. The caller adds them to
        node.unrepresented."""
        pool = node.pool
        if pool is None:
            pool = node.pool = self.pool_index(depth, suffix)
        if refused and self.admission is not None:
            all_counts, totals = self.admission_counts, self.admission_totals
            if self.admission == "global":
                pool = 0
        else:
            all_counts, totals = self.counts, self.totals
        counts = all_counts[pool]
        if counts is None:
            counts = all_counts[pool] = {}
        counts[symbol] = counts.get(symbol, 0) + count
        totals[pool] += count

    def n_refused(self, node, depth):
        """How many of node's unrepresented counts are in the admission
        pools (0 without them)."""
        if self.admission is None or depth == 0:
            return 0
        return min(node.unrepresented, node.continuation_count, self.min_count_to_extend - 1)

    def stats(self):
        stats = {
            "pools": sum(1 for c in self.counts if c is not None),
            "pool_entries": sum(len(c) for c in self.counts if c is not None),
        }
        if self.admission is not None:
            stats["admission_pools"] = sum(1 for c in self.admission_counts if c is not None)
            stats["admission_pool_entries"] = sum(len(c) for c in self.admission_counts if c is not None)
        return stats

    def __repr__(self):
        return "PrunedPools(n_pools={}, context={}, admission={!r})".format(
            self.n_pools, self.context, self.admission)


def _child_suffix(suffix, symbol, context):
    """The last context symbols of a child's path, from its parent's."""
    if context == 0:
        return ()
    suffix = suffix + (symbol,)
    return suffix[-context:] if len(suffix) > context else suffix


#################
# pruning
#
# Pruning never changes the counts of the nodes which are kept. The N of a
# removed child is added to the unrepresented count of its parent, so the
# observed continuations of every node are conserved and the estimators
# hand the removed mass to shorter contexts (or with PrunedPools, to the
# pool of the parent).


def _remove_child(node, symbol, pools=None, depth=None, suffix=None):
    """Remove a child (and its subtree), moving its count into the
    unrepresented count of node (and its symbol into node's pool, given
    node's depth and the last pools.context symbols of its path). Returns
    the removed child."""
    child = node.children.pop(symbol)
    node.unrepresented += child.N
    if pools is not None:
        pools.add(node, depth, suffix, symbol, child.N)
    return child


def prune_subtree_by_count(root, min_count, pools=None):
    """Remove every node (and its subtree) with N < min_count. Returns the
    number of nodes removed."""
    n_removed = 0
    context = 0 if pools is None else pools.context
    stack = [(root, 0, ())]
    while stack:
        node, depth, suffix = stack.pop()
        for symbol in list(node.children):
            child = node.children[symbol]
            if child.N < min_count:
                _remove_child(node, symbol, pools, depth, suffix)
                n_removed += count_subtree_nodes(child)
            else:
                stack.append((child, depth + 1, _child_suffix(suffix, symbol, context)))
    return n_removed


def prune_leaves(root, max_count=1, pools=None):
    """Remove every leaf below root with N <= max_count. Nodes which become
    leaves are kept until the next call. Returns the number of nodes
    removed."""
    n_removed = 0
    if pools is not None:
        return _prune_leaves_pooled(root, max_count, pools)
    stack = [root]
    while stack:
        node = stack.pop()
        for symbol in list(node.children):
            child = node.children[symbol]
            if (not child.children) and child.N <= max_count:
                _remove_child(node, symbol)
                n_removed += 1
            else:
                stack.append(child)
    return n_removed


def _prune_leaves_pooled(root, max_count, pools):
    """prune_leaves, keeping track of the depth and path suffix of each
    node for its pool."""
    n_removed = 0
    context = pools.context
    stack = [(root, 0, ())]
    while stack:
        node, depth, suffix = stack.pop()
        for symbol in list(node.children):
            child = node.children[symbol]
            if (not child.children) and child.N <= max_count:
                _remove_child(node, symbol, pools, depth, suffix)
                n_removed += 1
            elif child.children:
                stack.append((child, depth + 1, _child_suffix(suffix, symbol, context)))
    return n_removed


def prune_to_size(root, max_nodes, n_nodes=None, pools=None):
    """Remove all leaves with N == 1 and repeat until the tree has at most
    max_nodes nodes. If a pass removes nothing, the threshold is raised to
    the smallest leaf count. The counts of removed leaves move into the
    unrepresented counts of their parents (see prune_leaves), and their
    symbols into the parents' pools if pools (a PrunedPools) is given.

    n_nodes is the current number of nodes in the tree, counted if not
    given. Returns the number of nodes removed."""
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least 1")
    if n_nodes is None:
        n_nodes = count_subtree_nodes(root)
    n_removed = 0
    max_count = 1
    while n_nodes - n_removed > max_nodes:
        n_pass = prune_leaves(root, max_count, pools)
        if n_pass == 0:
            max_count = min(
                node.N for node in iter_nodes(root)
                if (node is not root) and not node.children
            )
        n_removed += n_pass
    return n_removed


def leaf_removal_costs(root, estimator):
    """The cost of removing each leaf of the tree, as a list of
    (bits, parent, symbol), in a fixed order (breadth first).

    The cost is Stolcke's (1998) relative entropy criterion: the KL
    divergence between the estimator's prediction in the context of the
    parent before and after the removal (each removal on its own), weighted
    by the number of times that context was continued, which is the expected
    number of extra bits needed to code data like that counted so far. It
    only counts the change of the prediction in the parent's own context,
    not that of the longer contexts which use it as their shorter context.

    A parent which is not used as a context (because a shorter suffix of it
    is missing or has no children, or it is longer than the estimator's
    max_context) does not affect any prediction, so its leaves cost 0.

    estimator needs levels(context_nodes, vocab_size) and
    score_node(levels, depth, node, vocab_size, known, only), as
    InterpolatedEstimator and LongestMatchingPrefixEstimator have.
    """
    return [entry[:3] for entry in _leaf_removal_costs(root, estimator)]


def _leaf_removal_costs(root, estimator):
    """leaf_removal_costs with the path of the parent, (bits, parent,
    symbol, path)."""
    vocab_size = estimator.n_symbols()
    max_context = estimator.max_context
    to_bits = 1.0/math.log(2)
    costs = []
    unused = (None, None)
    #the nodes of one depth, (path, node, (levels of the shorter contexts,
    #predictions of the next shorter context for its children)), with
    #levels None if the node is not used as a context
    frontier = [((), root, ([], None))]
    depth = 0
    while frontier:
        scored = {}
        next_nodes = []
        for path, node, (lower, known) in frontier:
            if not node.children:
                continue
            if lower is None:
                removal = None
            else:
                node_levels, probs, removal = estimator.score_node(lower, depth, node, vocab_size, known)
                weight = node.continuation_count*to_bits
                scored[path] = (node_levels, probs)
            for symbol, child in node.children.items():
                if child.children:
                    next_nodes.append((path + (symbol,), child))
                else:
                    costs.append((0.0 if removal is None else weight*removal[symbol], node, symbol, path))
        depth += 1
        too_long = (max_context is not None) and depth > max_context
        frontier = [
            (path, node, unused if too_long else scored.get(path[1:], unused))
            for path, node in next_nodes
        ]
    return costs


class CountPruner(object):
    """Prune to size by removing the leaves with the smallest counts, see
    prune_to_size."""

    def __call__(self, root, max_nodes, n_nodes=None, pools=None):
        return prune_to_size(root, max_nodes, n_nodes, pools)

    def __repr__(self):
        return "CountPruner()"


class PoolCostPruner(object):
    """Prune to size by removing the leaves whose counts their parent's
    PrunedPools pool would reconstruct best, an O(1) cost per leaf.

    Removing the leaf for symbol s with count c from a node with
    unrepresented count u puts c into the node's pool. Of the node's u + c
    unrepresented continuations (at least) c were s, the pool afterwards
    says a fraction q'(s) = (pool[s] + c)/(pool total + c) of them are, so
    the cost is

        c*log((c/(u + c))/q'(s))

    (clipped at 0), the extra nats for the c continuations if they were
    coded by the pool's share of the unrepresented count instead of their
    own count. It is 0 for a node whose pool holds only its own pruned
    counts, which reconstructs them exactly. Ties go to the smaller count,
    then the deeper leaf.

    Each round scores every leaf against the pools as they are and removes
    the cheapest ones, up to the number still needed. If that isn't enough
    (fewer leaves than nodes to remove), the nodes which became leaves are
    scored in the next round. Needs the pools (see _SizeLimited).
    """

    def __call__(self, root, max_nodes, n_nodes=None, pools=None):
        if pools is None:
            raise ValueError("PoolCostPruner needs PrunedPools")
        if max_nodes < 1:
            raise ValueError("max_nodes must be at least 1")
        if n_nodes is None:
            n_nodes = count_subtree_nodes(root)
        n_removed = 0
        while n_nodes - n_removed > max_nodes:
            leaves = self.leaf_costs(root, pools)
            if not leaves:
                break
            leaves.sort(key=lambda leaf: leaf[:3])
            for _, _, _, node, depth, suffix, symbol in leaves[:n_nodes - n_removed - max_nodes]:
                _remove_child(node, symbol, pools, depth, suffix)
            n_removed += min(len(leaves), n_nodes - n_removed - max_nodes)
        return n_removed

    @staticmethod
    def leaf_costs(root, pools):
        """[(cost, count, -depth, parent, parent depth, parent suffix,
        symbol)] for every leaf below root."""
        log = math.log
        context = pools.context
        counts, totals = pools.counts, pools.totals
        leaves = []
        stack = [(root, 0, ())]
        while stack:
            node, depth, suffix = stack.pop()
            if not node.children:
                continue
            index = node.pool
            if index is None:
                index = pools.pool_index(depth, suffix)
            pool = counts[index]
            total = totals[index]
            u = node.unrepresented
            for symbol, child in node.children.items():
                if child.children:
                    stack.append((child, depth + 1, _child_suffix(suffix, symbol, context)))
                    continue
                c = child.N
                in_pool = 0 if pool is None else pool.get(symbol, 0)
                cost = c*log(c*(total + c)/((u + c)*(in_pool + c)))
                leaves.append((max(cost, 0.0), c, -depth - 1, node, depth, suffix, symbol))
        return leaves

    def __repr__(self):
        return "PoolCostPruner()"


class EntropyPruner(object):
    """Prune to size by repeatedly removing the leaf whose removal changes
    the estimator's predictions least (see leaf_removal_costs).

    Every leaf is scored against the tree before the pruning, and the costs
    are not updated as other leaves go (as in Stolcke 1998). A node which
    becomes a leaf when its last child is removed is scored then, and
    competes with the remaining leaves from that point on, so a tree can be
    pruned well below its number of internal nodes.
    """

    def __init__(self, estimator):
        """
        estimator: the estimator the predictions are made with, on the root
          of the tree being pruned.
        """
        self.estimator = estimator

    def _leaf_cost(self, root, path, symbol, vocab_size):
        """The cost in bits of removing the leaf child for symbol of the
        node at path."""
        node = root.walk(path)
        nodes = matching_context_nodes(root, path, len(path), self.estimator.max_context)
        if nodes[-1] is not node:
            return 0.0
        lower = self.estimator.levels(nodes[:-1], vocab_size)
        removal = self.estimator.score_node(lower, len(path), node, vocab_size, only=symbol)[2]
        return node.continuation_count*removal[symbol]/math.log(2)

    def __call__(self, root, max_nodes, n_nodes=None, pools=None):
        """Prune root down to max_nodes nodes. Returns the number of nodes
        removed."""
        if pools is not None or getattr(self.estimator, "pools", None) is not None:
            raise NotImplementedError("entropy pruning doesn't support PrunedPools yet")
        if root is not self.estimator.root:
            raise ValueError("the estimator must be on the tree being pruned")
        if max_nodes < 1:
            raise ValueError("max_nodes must be at least 1")
        if n_nodes is None:
            n_nodes = count_subtree_nodes(root)
        if n_nodes <= max_nodes:
            return 0
        vocab_size = self.estimator.n_symbols()
        #(bits, order, path of the parent, symbol), the order breaks ties
        #(breadth first, then in the order nodes become leaves)
        heap = [
            (bits, order, path, symbol)
            for order, (bits, _, symbol, path) in enumerate(_leaf_removal_costs(root, self.estimator))
        ]
        heapq.heapify(heap)
        order = len(heap)
        n_removed = 0
        while heap and n_nodes - n_removed > max_nodes:
            _, _, path, symbol = heapq.heappop(heap)
            parent = root.walk(path)
            _remove_child(parent, symbol)
            n_removed += 1
            if path and not parent.children:
                #the parent is a leaf now
                grandparent_path = path[:-1]
                bits = self._leaf_cost(root, grandparent_path, path[-1], vocab_size)
                heapq.heappush(heap, (bits, order, grandparent_path, path[-1]))
                order += 1
        return n_removed

    def __repr__(self):
        return "EntropyPruner({!r})".format(self.estimator)


#################
# subsequence samplers
#
# A sampler is called as sampler(seq) and yields the subsequences of seq which
# should be counted. Samplers are generators and MarkovModel.update counts
# each subsequence as soon as it is yielded, so samplers which look at the
# tree see the counts of the subsequences yielded before.


class SlidingWindowSampler(object):
    """Windows of a fixed width starting every stride positions.

    stride=1 counts every n-gram up to length width (the classic n-gram tree),
    stride=width chops the input into non-overlapping chunks.

    If truncate_end is True, windows which would run past the end of the
    sequence are shortened, otherwise they are skipped.
    """

    def __init__(self, width, stride=1, truncate_end=True):
        if width < 1 or stride < 1:
            raise ValueError("width and stride must be at least 1")
        self.width = width
        self.stride = stride
        self.truncate_end = truncate_end

    def __call__(self, seq):
        for i in range(0, len(seq), self.stride):
            if (i + self.width > len(seq)) and not self.truncate_end:
                break
            yield seq[i:i+self.width]

    def __repr__(self):
        return "SlidingWindowSampler(width={}, stride={})".format(self.width, self.stride)


class NovelSubsequenceSampler(object):
    """Yield subsequences which extend until they reach a subsequence not yet
    in the tree (or max_width symbols, or the end of the input), so each
    counted subsequence adds at most one new node.

    With stride=None the next subsequence starts right where the previous one
    ended, so the yielded subsequences do not overlap (an LZ78 style parse).
    Otherwise each subsequence starts stride positions after the previous one.
    """

    def __init__(self, root, max_width=None, stride=None):
        if (max_width is not None) and max_width < 1:
            raise ValueError("max_width must be at least 1")
        if (stride is not None) and stride < 1:
            raise ValueError("stride must be at least 1")
        self.root = root
        self.max_width = max_width
        self.stride = stride

    def __call__(self, seq):
        i = 0
        while i < len(seq):
            node = self.root
            width = 0
            while (self.max_width is None or width < self.max_width) and i + width < len(seq):
                node = node.children.get(seq[i+width])
                width += 1
                if node is None:
                    break
            yield seq[i:i+width]
            if self.stride is None:
                i += width
            else:
                i += self.stride

    def __repr__(self):
        return "NovelSubsequenceSampler(max_width={}, stride={})".format(self.max_width, self.stride)


#################
# probability estimators
#
# An estimator has calc_probs(seq), which returns the probability of each
# symbol of seq given the symbols before it.


def matching_context_nodes(root, seq, end, max_context=None):
    """The nodes for the matching prefixes of seq[end], shortest first.

    The returned list starts with root, followed by the nodes for
    seq[end-1:end], seq[end-2:end], ... until a prefix is not in the tree or
    has no children (or max_context symbols are reached). The last node is
    the longest matching prefix. A node without children has nothing to say
    about which symbol comes next, even if it has unrepresented
    continuations, so it is not used as a context.
    """
    max_length = end
    if max_context is not None:
        max_length = min(end, max_context)
    nodes = [root]
    for length in range(1, max_length + 1):
        node = root.walk(seq[end-length:end])
        if (node is None) or (not node.children):
            break
        nodes.append(node)
    return nodes


def iter_context_nodes(root, seq, max_context=None):
    """matching_context_nodes(root, seq, i, max_context) for each position i
    of seq in turn, found incrementally: the nodes of the suffixes ending at
    i are the children of those ending at i - 1, so each position costs
    O(context length) instead of a walk from the root for every length."""
    #suffix_nodes[k] is the node for the suffix of length k + 1, up to the
    #first suffix which is not in the tree
    suffix_nodes = []
    for symbol in seq:
        nodes = [root]
        for node in suffix_nodes:
            if not node.children:
                break
            nodes.append(node)
        yield nodes
        next_nodes = []
        child = root.children.get(symbol) if max_context != 0 else None
        if child is not None:
            next_nodes.append(child)
            for node in suffix_nodes:
                if (max_context is not None) and len(next_nodes) >= max_context:
                    break
                child = node.children.get(symbol)
                if child is None:
                    break
                next_nodes.append(child)
        suffix_nodes = next_nodes


def ney_discount(root):
    """Ney's estimate of the absolute discount, n1/(n1 + 2*n2), where n1 and
    n2 are the numbers of nodes below root (root itself excluded) with
    N == 1 and N == 2."""
    n1 = n2 = 0
    for node in iter_nodes(root):
        if node is root:
            continue
        if node.N == 1:
            n1 += 1
        elif node.N == 2:
            n2 += 1
    if n1 + n2 == 0:
        raise ValueError("no nodes with a count of 1 or 2 to estimate a discount from")
    return n1/(n1 + 2*n2)


#below this, the symbols which could have had some unrepresented
#continuations get (almost) no probability from the shorter context, and
#unrepresented counts are spread over every symbol instead
_MIN_UNCOVERED = 1e-6


def _unrepresented_shares(unrepresented, late, other_mass):
    """Share out the unrepresented continuations of a node over the symbols
    they could have been, in proportion to a base distribution q.

    Unrepresented continuations are counted in order. Each one was a symbol
    which had no child at that point: one without a child now, or one whose
    child was created later, after prior_unrepresented of them had been
    counted (see MarkovNode.prior_unrepresented). Each continuation is spread
    over the symbols it could have been in proportion to q.

    late: [(prior_unrepresented, symbol, q(symbol))] for the children with
      prior_unrepresented > 0.
    other_mass: the sum of q over the symbols without a child.

    Returns ({symbol: share}, other_share), where a late child gets
    share*q(symbol) and a symbol without a child other_share*q(symbol), which
    sum to unrepresented. Returns None if some continuations have (almost)
    nothing left to go to."""
    late = sorted(late, key=lambda entry: entry[0])
    eligible = other_mass + math.fsum(q for _, _, q in late)
    done = 0
    share = 0.0
    shares = {}
    for prior, symbol, q in late:
        prior = min(prior, unrepresented)
        if prior > done:
            if eligible <= _MIN_UNCOVERED:
                return None
            share += (prior - done)/eligible
            done = prior
        shares[symbol] = share
        eligible -= q
    if unrepresented > done:
        if other_mass <= _MIN_UNCOVERED:
            return None
        share += (unrepresented - done)/other_mass
    return shares, share


def _other_children_kl(probs, prob_after, removed, cache, key):
    """sum over the children other than removed of p*log(p/p_after). The
    sum over all children is cached under key (if not None), as removals
    with the same key change the other children the same way."""
    if (key is not None) and (key in cache):
        total = cache[key]
    else:
        total = math.fsum(p*math.log(p/prob_after(s)) for s, p in probs.items())
        if key is not None:
            cache[key] = total
    p = probs[removed]
    return total - p*math.log(p/prob_after(removed))


class LongestMatchingPrefixEstimator(object):
    """Condition each symbol on the longest matching prefix, the longest run
    of the symbols just before it which is a path in the tree ending at a node
    with at least one child, and estimate

        p(symbol) = (symbol_count + smoothing/n_symbols + spread)/(continuation_count + smoothing)

    where continuation_count is N - terminal_count of the prefix node,
    symbol_count is the N of its child for the symbol (0 if there is none)
    and n_symbols is the number of possible symbols. spread shares out the
    unrepresented count of the prefix node (continuations which have no
    child): with exclude_children each one is spread evenly over the symbols
    it could have been (see _unrepresented_shares), otherwise every
    symbol gets the same share.
    """

    def __init__(self, root, smoothing=1.0, max_context=None, vocab_size=None, exclude_children=True,
                 exclude_late_children=False):
        """
        root: MarkovNode
        smoothing: float
          the additive smoothing parameter.
        max_context: int, optional
          the maximum number of preceding symbols to match. None means no
          limit, but the cost of matching grows with the context length.
        vocab_size: int, optional
          the number of possible symbols, by default the number of children
          of the root. Set it (e.g. to 256 for bytes) for probabilities which
          sum to 1 over every possible symbol.
        exclude_children: bool
          give the unrepresented counts only to the symbols which could have
          been them, see _unrepresented_shares.
        exclude_late_children: bool
          treat every child as if it had existed before any unrepresented
          continuations were counted, so none of them get any.
        """
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        if (vocab_size is not None) and vocab_size < 1:
            raise ValueError("vocab_size must be at least 1")
        self.root = root
        self.smoothing = smoothing
        self.max_context = max_context
        self.vocab_size = vocab_size
        self.exclude_children = exclude_children
        self.exclude_late_children = exclude_late_children

    def n_symbols(self):
        if self.vocab_size is None:
            return max(1, len(self.root.children))
        return self.vocab_size

    def _late(self, children, n_symbols):
        if self.exclude_late_children:
            return []
        return [
            (child.prior_unrepresented, s, 1.0/n_symbols)
            for s, child in children.items() if child.prior_unrepresented
        ]

    def _spreads_from(self, unrepresented, late, n_children, n_symbols):
        """(spread of the other children, {symbol: spread} for late
        children or None, spread of the symbols without a child)."""
        if unrepresented and self.exclude_children:
            other_mass = max(0, n_symbols - n_children)/n_symbols
            shares = _unrepresented_shares(unrepresented, late, other_mass)
            if shares is not None:
                late_shares, other_share = shares
                late_spreads = {s: share/n_symbols for s, share in late_shares.items()} or None
                return 0.0, late_spreads, other_share/n_symbols
        spread = unrepresented/n_symbols
        return spread, None, spread

    def _spreads(self, node, n_symbols):
        if not (node.unrepresented and self.exclude_children):
            spread = node.unrepresented/n_symbols
            return spread, None, spread
        return self._spreads_from(
            node.unrepresented, self._late(node.children, n_symbols), len(node.children), n_symbols
        )

    def context_node(self, seq, end):
        """The node for the longest matching prefix of seq[end].

        Prefixes seq[end-1:end], seq[end-2:end], ... are tried in turn until
        one is not in the tree or has no observed continuations, and the last
        valid one is returned (the root if there is none)."""
        return matching_context_nodes(self.root, seq, end, self.max_context)[-1]

    def _prob_with(self, prefix_node, symbol, spreads, n_symbols):
        child_spread, late_spreads, other_spread = spreads
        total = prefix_node.continuation_count + self.smoothing
        child = prefix_node.children.get(symbol)
        if child is None:
            return (self.smoothing/n_symbols + other_spread)/total
        spread = child_spread
        if late_spreads is not None:
            spread = late_spreads.get(symbol, child_spread)
        return (child.N + self.smoothing/n_symbols + spread)/total

    def symbol_prob(self, prefix_node, symbol):
        n_symbols = self.n_symbols()
        return self._prob_with(prefix_node, symbol, self._spreads(prefix_node, n_symbols), n_symbols)

    def prob(self, context, symbol):
        context = list(context)
        return self.symbol_prob(self.context_node(context, len(context)), symbol)

    def prob_from_context_nodes(self, context_nodes, symbol):
        """The probability of symbol given the chain of matching context
        nodes, root first (as returned by matching_context_nodes)."""
        return self.symbol_prob(context_nodes[-1], symbol)

    def probs_from_context_nodes(self, context_nodes, symbols):
        n_symbols = self.n_symbols()
        node = context_nodes[-1]
        spreads = self._spreads(node, n_symbols)
        return [self._prob_with(node, s, spreads, n_symbols) for s in symbols]

    def calc_probs(self, seq):
        return [
            self.symbol_prob(nodes[-1], symbol)
            for nodes, symbol in zip(iter_context_nodes(self.root, seq, self.max_context), seq)
        ]

    #the interface used by leaf_removal_costs, see InterpolatedEstimator

    def extend_levels(self, levels, depth, node, vocab_size=None):
        return levels + [node]

    def levels(self, context_nodes, vocab_size=None):
        return list(context_nodes)

    def score_node(self, levels, depth, node, vocab_size=None, known=None, only=None):
        """See InterpolatedEstimator.score_node. The predictions are not
        needed by the longer contexts here, so None is returned for them."""
        costs = self.removal_costs(levels, depth, node, vocab_size)
        if only is not None:
            costs = {only: costs[only]}
        return levels + [node], None, costs

    def removal_costs(self, levels, depth, node, vocab_size=None):
        """{symbol: KL divergence in nats} between the prediction in the
        context of node before and after removing its leaf child for symbol,
        for every leaf child. levels are the shorter contexts."""
        n_symbols = self.n_symbols() if vocab_size is None else vocab_size
        children = node.children
        n_children = len(children)
        unrepresented = node.unrepresented
        base = self.smoothing/n_symbols
        total = node.continuation_count + self.smoothing
        late = self._late(children, n_symbols)
        spreads = self._spreads_from(unrepresented, late, n_children, n_symbols)
        probs = {s: self._prob_with(node, s, spreads, n_symbols) for s in children}
        other_prob = (base + spreads[2])/total
        other_mass = max(0, n_symbols - n_children)*other_prob

        cache = {}
        costs = {}
        for symbol, child in children.items():
            if child.children:
                continue
            p = probs[symbol]
            if n_children == 1 and depth > 0:
                #node is left without children and stops being a context, the
                #next shorter one is used instead
                costs[symbol] = self._kl_to_shorter_context(p, other_prob, symbol, levels[-1], n_symbols)
                continue
            after = self._spreads_from(
                unrepresented + child.N, [e for e in late if e[1] != symbol], n_children - 1, n_symbols
            )
            child_after, late_after, other_after = after

            def prob_after(s):
                spread = child_after
                if late_after is not None:
                    spread = late_after.get(s, child_after)
                return (children[s].N + base + spread)/total

            key = child_after if late_after is None else None
            kl = p*math.log(p*total/(base + other_after))
            kl += _other_children_kl(probs, prob_after, symbol, cache, key)
            if other_mass > 0:
                kl += other_mass*math.log((base + spreads[2])/(base + other_after))
            costs[symbol] = max(kl, 0.0)
        return costs

    def _kl_to_shorter_context(self, p_symbol, p_other, symbol, shorter, n_symbols):
        """KL(p || prediction of the shorter context) where p gives p_symbol to
        symbol and p_other to every other symbol."""
        spreads = self._spreads(shorter, n_symbols)
        kl = p_symbol*math.log(p_symbol/self._prob_with(shorter, symbol, spreads, n_symbols))
        n_rest = n_symbols - 1
        for s in shorter.children:
            if s != symbol:
                kl += p_other*math.log(p_other/self._prob_with(shorter, s, spreads, n_symbols))
                n_rest -= 1
        if n_rest > 0:
            #the rest have no child in the shorter context and all get the
            #same probability there
            p_shorter = (self.smoothing/n_symbols + spreads[2])/(shorter.continuation_count + self.smoothing)
            kl += n_rest*p_other*math.log(p_other/p_shorter)
        return max(kl, 0.0)


class InterpolatedEstimator(object):
    """Mix the counts of every matching prefix length, from the root up to
    the longest matching prefix, by recursively smoothing each context
    towards the next shorter one (interpolated absolute discounting with a
    Dirichlet/Pitman-Yor style concentration),

        p_base(s) = 1/vocab_size
        p_k(s) = (max(c_k(s) - discount_k, 0) + w_k(s)*p_{k-1}(s))/(C_k + concentration_k)

    where for the context node of depth k (the root has depth 0) c_k(s) is
    the N of its child for s, C_k is its continuation_count and d_k is its
    number of children. The probability of the symbol is p_K(s) for the
    longest matching prefix. The weight of the shorter context is

        w_k(s) = concentration_k + discount_k*d_k + share_k(s)

    where share_k(s)*p_{k-1}(s) is the part of the node's unrepresented
    count u_k given to s. Continuations which were pruned away (or never got
    a node because the tree was full) are counted in u_k. With
    exclude_children, each of them is spread over the symbols it could have
    been, in proportion to p_{k-1} (see _unrepresented_shares): symbols with
    no child, or whose child was created after it was counted. With
    exclude_children=False every symbol gets share_k(s) = u_k, which is
    cheaper but gives too much to the symbols with a child and too little to
    new ones. Excluding costs a sum over the children of the context nodes
    with unrepresented counts.

    With pools (a PrunedPools, which the counter must fill), the
    unrepresented count is instead given out by the node's pool,

        p_k(s) = (max(c_k(s) - discount_k, 0) + w_k*p_{k-1}(s) + (1 - e_k)*u_k*q_k(s))/(C_k + concentration_k)
        w_k = concentration_k + discount_k*d_k + e_k*u_k

    with q_k the normalized counts of the pool and e_k the pool_discount,
    the fraction of the unrepresented count given to the shorter context
    (as the discount does for the counts of the children, which pruned
    counts would otherwise not have). This costs one lookup per level
    whatever the number of children. (A node with an unrepresented count but no pool, e.g. from
    a tree pruned without the pools, shares it out as with
    exclude_children=False.)

    Since the children's N plus u_k sum to C_k for trees filled by
    MarkovNode.update or SuffixCounter and pruned by the pruning functions
    here, the probabilities sum to 1.

    discount = 0 gives a hierarchical Dirichlet (additive smoothing towards
    the shorter context), concentration = 0 gives pure interpolated absolute
    discounting.
    """

    def __init__(self, root, discount=0.75, concentration=1.0, vocab_size=None, max_context=None,
                 exclude_children=True, exclude_late_children=False, pools=None, pool_discount=0.0):
        """
        root: MarkovNode
        discount: float or list of floats
          the absolute discount, 0 <= discount <= 1. A list gives the discount
          for each context depth starting with the root, the last value is
          used for every deeper context.
        concentration: float or list of floats
          the weight of the shorter context's prediction, must be greater
          than -discount at each depth. A list works as for discount.
        vocab_size: int, optional
          the number of possible symbols for the uniform base distribution,
          by default the number of children of the root.
        max_context: int, optional
          the maximum number of preceding symbols to match.
        exclude_children: bool
          give the unrepresented counts only to the symbols which could have
          been them, see _unrepresented_shares.
        exclude_late_children: bool
          treat every child as if it had existed before any unrepresented
          continuations were counted, so none of them get any.
        pools: PrunedPools, optional
          give the unrepresented counts out by the pools of the nodes
          instead, exclude_children and exclude_late_children must be False.
        pool_discount: float or list of floats
          with pools, the fraction of the unrepresented count of a node given
          to the shorter context instead of the node's pool, between 0 and
          1. A list works as for discount.
        """
        if (pools is not None) and (exclude_children or exclude_late_children):
            raise ValueError("pools replace exclude_children and exclude_late_children, which must be False")
        self.root = root
        self.pools = pools
        self.pool_discounts = self._as_list(pool_discount, "pool_discount")
        if not all(0 <= e <= 1 for e in self.pool_discounts):
            raise ValueError("pool_discount must be between 0 and 1")
        self.discounts = self._as_list(discount, "discount")
        self.concentrations = self._as_list(concentration, "concentration")
        self._parameters = {}
        for depth in range(max(len(self.discounts), len(self.concentrations))):
            discount, concentration = self.parameters(depth)
            if not (0 <= discount <= 1):
                raise ValueError("discount must be between 0 and 1")
            if concentration <= -discount:
                raise ValueError("concentration must be greater than -discount")
        if (vocab_size is not None) and vocab_size < 1:
            raise ValueError("vocab_size must be at least 1")
        self.vocab_size = vocab_size
        self.max_context = max_context
        self.exclude_children = exclude_children
        self.exclude_late_children = exclude_late_children
        #(key, late, other_mass) for the root, see _uniform_lower_terms
        self._root_terms = None

    @staticmethod
    def _as_list(value, name):
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                raise ValueError("{} must not be empty".format(name))
            return list(value)
        return [value]

    def parameters(self, depth):
        """The (discount, concentration) used for a context of length depth."""
        parameters = self._parameters.get(depth)
        if parameters is None:
            discount = self.discounts[min(depth, len(self.discounts) - 1)]
            concentration = self.concentrations[min(depth, len(self.concentrations) - 1)]
            parameters = self._parameters[depth] = (discount, concentration)
        return parameters

    def n_symbols(self):
        if self.vocab_size is None:
            return max(1, len(self.root.children))
        return self.vocab_size

    def context_nodes(self, seq, end):
        return matching_context_nodes(self.root, seq, end, self.max_context)

    #A chain of context nodes is turned into levels, one tuple per node with
    #observed continuations, (children, discount, child_weight, other_weight,
    #late_weights, total, pool, pool_weight, admission_pool,
    #admission_weight), from which the probability of any symbol follows in
    #one pass. late_weights is None or {symbol: weight} for the children
    #with their own share of the unrepresented count. pool and
    #admission_pool are None or the node's pool counts {symbol: count},
    #which add pool_weight*count (admission_weight*count) to the numerator
    #of the symbol.

    def _weights_from(self, shared, unrepresented, late, other_mass):
        """(child_weight, other_weight, late_weights), see the levels."""
        if unrepresented and self.exclude_children:
            shares = _unrepresented_shares(unrepresented, late, other_mass)
            if shares is not None:
                late_shares, other_share = shares
                late_weights = {s: shared + share for s, share in late_shares.items()} or None
                return shared, shared + other_share, late_weights
        weight = shared + unrepresented
        return weight, weight, None

    def _late(self, children, lower):
        if self.exclude_late_children:
            return []
        return [
            (child.prior_unrepresented, s, lower[s])
            for s, child in children.items() if child.prior_unrepresented
        ]

    def _uniform_lower_terms(self, node, vocab_size):
        """(late, other_mass) for a node whose shorter context predicts
        every symbol with 1/vocab_size, i.e. the root. They only change when
        the node's children do, which also changes the number of children
        (a new child) or the unrepresented count (a removed one), so they
        are cached for the root."""
        key = (len(node.children), node.unrepresented, vocab_size)
        if node is self.root and self._root_terms is not None and self._root_terms[0] == key:
            return self._root_terms[1:]
        q = 1.0/vocab_size
        late = [] if self.exclude_late_children else [
            (child.prior_unrepresented, s, q)
            for s, child in node.children.items() if child.prior_unrepresented
        ]
        other_mass = 1.0 - math.fsum(q for _ in node.children)
        if node is self.root:
            self._root_terms = (key, late, other_mass)
        return late, other_mass

    def _level(self, depth, node, lower_probs, vocab_size=None):
        """The level for node, or None if it has no observed continuations.
        lower_probs(children) gives the prediction of the shorter contexts
        for each of the symbols of children (a dict) in order, or if
        vocab_size is given they predict 1/vocab_size for every symbol."""
        n_continued = node.continuation_count
        if n_continued <= 0:
            return None
        discount, concentration = self.parameters(depth)
        children = node.children
        shared = concentration + discount*len(children)
        unrepresented = node.unrepresented
        if self.pools is not None:
            pool, pool_weight = None, 0.0
            admission_pool, admission_weight = None, 0.0
            if unrepresented:
                pools = self.pools
                index = node.pool
                #pools.n_refused inline
                refused = 0
                if depth and pools.admission is not None:
                    refused = min(unrepresented, n_continued, pools.min_count_to_extend - 1)
                if refused:
                    a_index = 0 if pools.admission == "global" else index
                    a_counts = None if a_index is None else pools.admission_counts[a_index]
                    if a_counts:
                        unrepresented -= refused
                    else:
                        refused = 0
                counts = None if index is None else pools.counts[index]
                if unrepresented and counts:
                    to_lower = self.pool_discounts[min(depth, len(self.pool_discounts) - 1)]*unrepresented
                    shared += to_lower
                    pool, pool_weight = counts, (unrepresented - to_lower)/pools.totals[index]
                else:
                    shared += unrepresented
                if refused:
                    admission_pool = a_counts
                    admission_weight = refused/pools.admission_totals[a_index]
            return (children, discount, shared, shared, None, n_continued + concentration,
                    pool, pool_weight, admission_pool, admission_weight)
        if unrepresented and self.exclude_children:
            if vocab_size is not None:
                late, other_mass = self._uniform_lower_terms(node, vocab_size)
            else:
                lower = lower_probs(children)
                late = [] if self.exclude_late_children else [
                    (child.prior_unrepresented, s, q)
                    for (s, child), q in zip(children.items(), lower) if child.prior_unrepresented
                ]
                other_mass = 1.0 - math.fsum(lower)
            weights = self._weights_from(shared, unrepresented, late, other_mass)
        else:
            weights = self._weights_from(shared, unrepresented, (), 0.0)
        return (children, discount) + weights + (n_continued + concentration, None, 0.0, None, 0.0)

    def extend_levels(self, levels, depth, node, vocab_size=None):
        """levels with the context node of the given depth added on top."""
        if vocab_size is None:
            vocab_size = self.n_symbols()
        level = self._level(
            depth, node, lambda children: [self._level_prob(levels, s, vocab_size) for s in children],
            None if levels else vocab_size,
        )
        if level is None:
            #no evidence at this depth, pass the shorter context through
            return levels
        return levels + [level]

    def levels(self, context_nodes, vocab_size=None):
        """The levels of a chain of context nodes, root first. The
        predictions of the shorter levels needed along the way are memoized,
        so each one is computed once."""
        if vocab_size is None:
            vocab_size = self.n_symbols()
        levels = []
        #memo[i][symbol] is the prediction of levels[:i+1] for symbol
        memo = []

        def lower_prob(symbol):
            j = len(levels) - 1
            while j >= 0 and symbol not in memo[j]:
                j -= 1
            prob = 1.0/vocab_size if j < 0 else memo[j][symbol]
            for i in range(j + 1, len(levels)):
                children, discount, child_weight, other_weight, late_weights, total, pool, pool_weight, admission_pool, admission_weight = levels[i]
                child = children.get(symbol)
                if child is None:
                    prob = other_weight*prob
                else:
                    weight = child_weight
                    if late_weights is not None:
                        weight = late_weights.get(symbol, child_weight)
                    prob = max(child.N - discount, 0) + weight*prob
                if pool is not None:
                    prob += pool_weight*pool.get(symbol, 0)
                if admission_pool is not None:
                    prob += admission_weight*admission_pool.get(symbol, 0)
                prob /= total
                memo[i][symbol] = prob
            return prob

        def lower_probs(children):
            #lower_prob for each symbol, with the usual cases inline: known
            #already, or one step up from the level below
            top = len(levels) - 1
            known = memo[top]
            below = memo[top - 1] if top > 0 else None
            top_children, discount, child_weight, other_weight, late_weights, total, pool, pool_weight, admission_pool, admission_weight = levels[top]
            out = []
            for symbol in children:
                prob = known.get(symbol)
                if prob is None:
                    prev = base if below is None else below.get(symbol)
                    if prev is None:
                        prob = lower_prob(symbol)
                    else:
                        child = top_children.get(symbol)
                        if child is None:
                            prob = other_weight*prev
                        else:
                            weight = child_weight
                            if late_weights is not None:
                                weight = late_weights.get(symbol, child_weight)
                            prob = max(child.N - discount, 0) + weight*prev
                        if pool is not None:
                            prob += pool_weight*pool.get(symbol, 0)
                        if admission_pool is not None:
                            prob += admission_weight*admission_pool.get(symbol, 0)
                        prob /= total
                        known[symbol] = prob
                out.append(prob)
            return out

        base = 1.0/vocab_size
        for depth, node in enumerate(context_nodes):
            level = self._level(depth, node, lower_probs, None if levels else vocab_size)
            if level is not None:
                levels.append(level)
                memo.append({})
        return levels

    @staticmethod
    def _level_prob(levels, symbol, vocab_size):
        prob = 1.0/vocab_size
        for children, discount, child_weight, other_weight, late_weights, total, pool, pool_weight, admission_pool, admission_weight in levels:
            child = children.get(symbol)
            if child is None:
                prob = other_weight*prob
            else:
                weight = child_weight
                if late_weights is not None:
                    weight = late_weights.get(symbol, child_weight)
                prob = max(child.N - discount, 0) + weight*prob
            if pool is not None:
                prob += pool_weight*pool.get(symbol, 0)
            if admission_pool is not None:
                prob += admission_weight*admission_pool.get(symbol, 0)
            prob /= total
        return prob

    def symbol_prob(self, context_nodes, symbol):
        """The probability of symbol given the chain of context nodes, root
        first."""
        vocab_size = self.n_symbols()
        return self._level_prob(self.levels(context_nodes, vocab_size), symbol, vocab_size)

    def prob(self, context, symbol):
        context = list(context)
        return self.symbol_prob(self.context_nodes(context, len(context)), symbol)

    def prob_from_context_nodes(self, context_nodes, symbol):
        """The probability of symbol given the chain of matching context
        nodes, root first (as returned by matching_context_nodes)."""
        return self.symbol_prob(context_nodes, symbol)

    def probs_from_context_nodes(self, context_nodes, symbols):
        vocab_size = self.n_symbols()
        levels = self.levels(context_nodes, vocab_size)
        return [self._level_prob(levels, s, vocab_size) for s in symbols]

    def calc_probs(self, seq):
        return [
            self.symbol_prob(nodes, symbol)
            for nodes, symbol in zip(iter_context_nodes(self.root, seq, self.max_context), seq)
        ]

    def removal_costs(self, levels, depth, node, vocab_size=None):
        """{symbol: KL divergence in nats} between the prediction in the
        context of node (of the given depth) before and after removing its
        leaf child for symbol, for every leaf child. levels are the levels of
        the shorter contexts of node.

        Removing a child with count c moves c into the unrepresented count
        (see _remove_child), so the total is unchanged and the weights of
        the shorter context change. Only the prediction in the context of
        node itself is considered, not the predictions of the longer contexts
        which use it as their shorter context."""
        return self.score_node(levels, depth, node, vocab_size)[2]

    def score_node(self, levels, depth, node, vocab_size=None, known=None, only=None):
        """Score the leaf children of node (which has children), given the
        levels of its shorter contexts. Returns (levels with node's added,
        {symbol: prediction in node's context} for its children,
        {symbol: removal cost in nats} for its leaf children, or only for
        the one given).

        known is optional, {symbol: prediction of levels} for some symbols,
        e.g. the predictions returned for the next shorter context, which
        saves computing them again."""
        if self.pools is not None:
            raise NotImplementedError("removal costs with PrunedPools aren't implemented yet")
        if vocab_size is None:
            vocab_size = self.n_symbols()
        discount, concentration = self.parameters(depth)
        children = node.children
        n_children = len(children)
        total = node.continuation_count + concentration
        shared = concentration + discount*n_children
        unrepresented = node.unrepresented
        lower = {}
        for s in children:
            q = None if known is None else known.get(s)
            lower[s] = self._level_prob(levels, s, vocab_size) if q is None else q
        level = self._level(
            depth, node, lambda symbols: [lower[s] for s in symbols], None if levels else vocab_size
        )
        child_weight, other_weight, late_weights = level[2:5]
        late = self._late(children, lower)
        other_lower = 1.0 - math.fsum(lower.values())

        def child_prob(s, child_weight, late_weights):
            weight = child_weight
            if late_weights is not None:
                weight = late_weights.get(s, child_weight)
            return (max(children[s].N - discount, 0) + weight*lower[s])/total

        probs = {s: child_prob(s, child_weight, late_weights) for s in children}
        other_mass = other_weight*max(0.0, other_lower)/total

        cache = {}
        costs = {}
        for symbol, child in children.items():
            if child.children or ((only is not None) and symbol != only):
                continue
            p = probs[symbol]
            if n_children == 1 and depth > 0:
                #node is left without children and stops being a context, so
                #the shorter context's prediction is used as it is
                kl = p*math.log(p/lower[symbol])
                if other_mass > 0:
                    kl += other_mass*math.log(other_weight/total)
                costs[symbol] = max(kl, 0.0)
                continue
            child_after, other_after, late_after = self._weights_from(
                shared - discount, unrepresented + child.N,
                [e for e in late if e[1] != symbol], other_lower + lower[symbol],
            )
            key = child_after if late_after is None else None
            kl = p*math.log(p*total/(other_after*lower[symbol]))
            kl += _other_children_kl(
                probs, lambda s: child_prob(s, child_after, late_after), symbol, cache, key
            )
            if other_mass > 0:
                kl += other_mass*math.log(other_weight/other_after)
            costs[symbol] = max(kl, 0.0)
        return levels + [level], probs, costs


#################
# models


class _SizeLimited(object):
    """The node budget shared by MarkovModel and SuffixCounter.

      max_nodes            a hard limit, see when_full.
      prune_threshold      whenever the tree grows past prune_threshold
                           nodes it is pruned back down to prune_threshold
                           nodes, and prune_threshold is multiplied by
                           growth_factor. This stops once prune_threshold
                           reaches max_nodes.
      when_full            what happens once the tree has max_nodes nodes.
                           "freeze": no new nodes are created, but the counts
                           of the existing nodes keep being updated and
                           continuations which would need a new node are
                           counted as unrepresented. "prune": the tree is
                           pruned down to (1 - full_prune_fraction)*max_nodes
                           nodes and keeps growing, every time it fills up.
      pruner               decides which nodes go, called as
                           pruner(root, max_nodes, n_nodes) and returning the
                           number of nodes removed. None means prune_to_size
                           (the leaves with the smallest counts go first),
                           EntropyPruner removes the leaves which change the
                           predictions least.
      pools                a PrunedPools (or None) which gets the symbols of
                           every unrepresented continuation, see PrunedPools.

    For example with prune_threshold=2**16, growth_factor=2 and
    max_nodes=2**20 the tree is pruned at 2**16, 2**17, 2**18 and 2**19 nodes
    and then grows to 2**20 nodes and stops growing (or is pruned every time
    it reaches 2**20 nodes with when_full="prune"). The total cost of the
    growth phase is a few passes over a tree of max_nodes nodes.

    Only nodes created through this object are tracked. If something else
    adds nodes to the tree, call recount.
    """

    def _init_size_limit(self, max_nodes, prune_threshold, growth_factor, track_nodes=False,
                         when_full="freeze", full_prune_fraction=0.25, pruner=None, pools=None):
        if (max_nodes is not None) and max_nodes < 1:
            raise ValueError("max_nodes must be at least 1")
        if (prune_threshold is not None) and prune_threshold < 1:
            raise ValueError("prune_threshold must be at least 1")
        if not growth_factor > 1:
            raise ValueError("growth_factor must be greater than 1")
        if when_full not in ("freeze", "prune"):
            raise ValueError("when_full must be 'freeze' or 'prune'")
        if not (0 < full_prune_fraction < 1):
            raise ValueError("full_prune_fraction must be between 0 and 1")
        self.max_nodes = max_nodes
        self.growth_factor = growth_factor
        self.when_full = when_full
        self.full_prune_fraction = full_prune_fraction
        self.pruner = pruner
        self.pools = pools
        if pools is not None:
            pools.set_min_count_to_extend(getattr(self, "min_count_to_extend", 1))
        self.prune_threshold = None
        self._set_prune_threshold(prune_threshold)
        self.n_nodes = None
        if track_nodes or (max_nodes is not None) or (prune_threshold is not None):
            self.recount()

    def _set_prune_threshold(self, threshold):
        if (threshold is not None) and (self.max_nodes is not None) and threshold >= self.max_nodes:
            #the hard limit takes over from here
            threshold = None
        self.prune_threshold = threshold

    def recount(self):
        """Recount the nodes in the tree. Returns the number of nodes."""
        self.n_nodes = count_subtree_nodes(self.root)
        return self.n_nodes

    def _max_new_nodes(self):
        if self.max_nodes is None:
            return None
        return max(0, self.max_nodes - self.n_nodes)

    def _count_new_nodes(self, n_new):
        """Track newly created nodes, pruning if the tree has grown past
        prune_threshold (or is full and when_full is "prune"). Returns True
        if the tree was pruned."""
        if self.n_nodes is None:
            return False
        self.n_nodes += n_new
        if (self.when_full == "prune") and (self.max_nodes is not None) and self.n_nodes >= self.max_nodes:
            self.prune(max(1, int(self.max_nodes*(1 - self.full_prune_fraction))))
            return True
        if (self.prune_threshold is None) or self.n_nodes <= self.prune_threshold:
            return False
        self.prune(self.prune_threshold)
        next_threshold = max(
            self.prune_threshold + 1,
            int(self.prune_threshold*self.growth_factor),
        )
        self._set_prune_threshold(next_threshold)
        return True

    def prune(self, max_nodes):
        """Prune the tree down to at most max_nodes nodes with the pruner.
        Returns the number of removed nodes."""
        n_nodes = count_subtree_nodes(self.root)
        pruner = prune_to_size if self.pruner is None else self.pruner
        if self.pools is None:
            n_removed = pruner(self.root, max_nodes, n_nodes)
        else:
            n_removed = pruner(self.root, max_nodes, n_nodes, pools=self.pools)
        if self.n_nodes is not None:
            self.n_nodes = n_nodes - n_removed
        return n_removed


class MarkovModel(_SizeLimited):
    """A count tree together with a way to fill it and a way to turn it into
    probabilities. The size of the tree can be limited with max_nodes and
    prune_threshold, see _SizeLimited.
    """

    def __init__(
        self,
        root=None,
        *,
        subsequence_sampler=None,
        pools=None,
        probability_estimator=None,
        max_nodes=None,
        prune_threshold=None,
        growth_factor=2.0,
        when_full="freeze",
        full_prune_fraction=0.25,
        pruner=None,
        min_count_to_extend=1,
    ):
        """
        root: MarkovNode, optional
          the tree, a new MarkovNode by default. Pass an existing root to
          share a tree between models.
        subsequence_sampler: optional
          decides which subsequences update counts, by default a
          NovelSubsequenceSampler on root.
        pools: PrunedPools, optional
          see _SizeLimited, before the estimator so its spec can refer to
          them.
        probability_estimator: optional
          by default a LongestMatchingPrefixEstimator on root.
        max_nodes: int, optional
          the hard limit on the number of nodes, None means no limit.
        prune_threshold: int, optional
          the tree size at which to prune for the first time, None means
          never prune.
        growth_factor: float
          the factor prune_threshold is multiplied by after each prune, must
          be greater than 1.
        when_full, full_prune_fraction, pruner:
          see _SizeLimited.
        min_count_to_extend: int
          a node other than the root only gets a new child once its N (the
          current occurrence included) is at least this, see
          MarkovNode.update and SuffixCounter.

        A sampler or estimator which looks at the tree should be built on the
        same root.
        """
        if root is None:
            root = MarkovNode()
        if subsequence_sampler is None:
            subsequence_sampler = NovelSubsequenceSampler(root)
        if probability_estimator is None:
            probability_estimator = LongestMatchingPrefixEstimator(root)
        self.root = root
        self.subsequence_sampler = subsequence_sampler
        self.probability_estimator = probability_estimator
        if min_count_to_extend < 1:
            raise ValueError("min_count_to_extend must be at least 1")
        self.min_count_to_extend = min_count_to_extend
        self._init_size_limit(
            max_nodes, prune_threshold, growth_factor,
            when_full=when_full, full_prune_fraction=full_prune_fraction, pruner=pruner,
            pools=pools,
        )

    def update(self, seq):
        """Count the sampled subsequences of seq, pruning whenever the tree
        grows past prune_threshold and not creating nodes past max_nodes.
        Returns the number of newly created nodes."""
        n_created = 0
        for subseq in self.subsequence_sampler(seq):
            n_new = self.root.update(
                subseq, max_new_nodes=self._max_new_nodes(), pools=self.pools,
                min_count_to_extend=self.min_count_to_extend,
            )
            n_created += n_new
            self._count_new_nodes(n_new)
        return n_created

    def calc_probs(self, seq):
        """The probability of each symbol of seq given the symbols of seq
        before it, without learning anything."""
        return self.probability_estimator.calc_probs(seq)

    #the interface of the batch (train, then test) benchmarks

    def train(self, seq):
        """Count seq, see update."""
        self.update(seq)

    def distribution(self, seq, end, symbols):
        """The probability of each of symbols coming after seq[:end]."""
        estimator = self.probability_estimator
        context_nodes = matching_context_nodes(self.root, seq, end, getattr(estimator, "max_context", None))
        return estimator.probs_from_context_nodes(context_nodes, list(symbols))

    def stats(self):
        n_nodes = self.n_nodes if self.n_nodes is not None else count_subtree_nodes(self.root)
        stats = {"nodes": n_nodes}
        if self.pools is not None:
            stats.update(self.pools.stats())
        return stats


class SuffixCounter(_SizeLimited):
    """Count the n-grams of a stream, up to length max_depth, one symbol at a
    time.

    After update has been called on every symbol of a sequence the tree is
    the same as the one SlidingWindowSampler(width=max_depth) gives for the
    whole sequence at once, but the counts are always up to date: after each
    symbol, every n-gram which ends at or before it has been counted.

    Each position of the stream starts a window. A window which has not yet
    reached max_depth symbols is open, its node counts the occurrence as a
    termination until the next symbol extends it, so the counts are
    consistent (and the estimators normalized) at every point.

    The nodes of the open windows are the nodes of the suffixes of the
    stream, which are exactly the contexts for predicting the next symbol,
    so context_nodes costs nothing and update costs O(max_depth).

    The size of the tree can be limited with max_nodes and prune_threshold,
    see _SizeLimited. A window whose next node can't be created (or was
    pruned away) is closed, its continuation is counted as unrepresented.
    """

    def __init__(
        self,
        max_depth,
        root=None,
        node_class=MarkovNode,
        max_nodes=None,
        prune_threshold=None,
        growth_factor=2.0,
        when_full="freeze",
        full_prune_fraction=0.25,
        pools=None,
        min_count_to_extend=1,
    ):
        """
        max_depth: int
          the length of the longest counted n-gram, contexts are at most
          max_depth - 1 symbols long.
        root: MarkovNode, optional
          the tree, a new node_class() by default.
        node_class: type
          the node type of a new tree.
        max_nodes, prune_threshold, growth_factor, when_full, full_prune_fraction, pools:
          see _SizeLimited. The pruner is the default (prune_to_size) unless
          a StreamingMarkovModel is given another one.
        min_count_to_extend: int
          a node other than the root only gets a new child once its N (the
          current occurrence included) is at least this. Otherwise the
          continuation is counted as unrepresented (and in its pool) and the
          window is closed, so with 2 each occurrence of a context extends
          it by at most one new node, and rare deep contexts never get
          nodes which would only be pruned again.
        """
        if min_count_to_extend < 1:
            raise ValueError("min_count_to_extend must be at least 1")
        self.min_count_to_extend = min_count_to_extend
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if root is None:
            root = node_class()
        self.max_depth = max_depth
        self.node_class = node_class
        self.root = root
        #(depth, node) of the open windows, shortest first
        self._open = []
        #the last max_depth - 1 symbols, to find the open windows after a prune
        self._history = collections.deque(maxlen=max_depth - 1)
        self._init_size_limit(
            max_nodes, prune_threshold, growth_factor, track_nodes=True,
            when_full=when_full, full_prune_fraction=full_prune_fraction, pools=pools,
        )

    def context_nodes(self, max_context=None):
        """The chain of context nodes for predicting the next symbol: the
        root, then the nodes for the last 1, 2, ... symbols, stopping at the
        first one which has no node or no children (as matching_context_nodes
        would for the whole stream)."""
        limit = self.max_depth - 1
        if max_context is not None:
            limit = min(limit, max_context)
        nodes = [self.root]
        for depth, node in self._open:
            if depth != len(nodes) or depth > limit or not node.children:
                break
            nodes.append(node)
        return nodes

    def update(self, symbol):
        """Count symbol as the next symbol of the stream. Returns the number
        of newly created nodes."""
        max_new_nodes = self._max_new_nodes()
        min_count = self.min_count_to_extend
        n_created = 0
        max_depth = self.max_depth
        root = self.root
        #the window starting at this symbol
        root.N += 1
        still_open = []
        for depth, node in [(0, root)] + self._open:
            if depth > 0:
                #the open window is continued
                node.terminal_count -= 1
            child = node.children.get(symbol)
            if child is None:
                refused = depth and node.N < min_count
                if refused or ((max_new_nodes is not None) and n_created >= max_new_nodes):
                    node.unrepresented += 1
                    if self.pools is not None:
                        self._pool_unrepresented(node, depth, symbol, refused)
                    continue
                child = node.make_child()
                node.children[symbol] = child
                n_created += 1
            child.N += 1
            child.terminal_count += 1
            if depth + 1 < max_depth:
                still_open.append((depth + 1, child))
        self._open = still_open
        self._history.append(symbol)
        if self._count_new_nodes(n_created):
            self._find_open_windows()
        return n_created

    def _pool_unrepresented(self, node, depth, symbol, refused=False):
        """Add a continuation of the node of the open window of the given
        depth (before symbol is added to the history) to its pool."""
        history = self._history
        k = min(depth, self.pools.context)
        suffix = [history[i] for i in range(len(history) - k, len(history))]
        self.pools.add(node, depth, suffix, symbol, 1, refused)

    def _find_open_windows(self):
        """Re-find the nodes of the open windows after a prune, closing the
        windows whose nodes were removed."""
        history = list(self._history)
        still_open = []
        for depth, _ in self._open:
            node = self.root.walk(history[len(history) - depth:])
            if node is not None:
                still_open.append((depth, node))
        self._open = still_open

    def __repr__(self):
        return "SuffixCounter(max_depth={}, n_nodes={})".format(self.max_depth, self.n_nodes)


class StreamingMarkovModel(object):
    """Online (predict, then learn) modelling of a stream of symbols.

    Each symbol is predicted from the counts of everything before it and then
    counted, so the sum of -log2 of the probabilities is the size an
    arithmetic coder driven by the model would compress the stream to.

        model = StreamingMarkovModel(
            counter=SuffixCounter(max_depth=6),
            estimator=InterpolatedEstimator(counter.root, vocab_size=256),
        )
        probs = model.process(data)
    """

    def __init__(self, counter, estimator, pruner=None):
        """
        counter: SuffixCounter
        estimator: an estimator on counter.root with a
          prob_from_context_nodes method and a max_context attribute.
        pruner: optional
          used by the counter whenever it prunes, e.g. an EntropyPruner on
          the estimator. None leaves the counter's pruner as it is.
        """
        if estimator.root is not counter.root:
            raise ValueError("the estimator must be built on the counter's root")
        self.counter = counter
        self.estimator = estimator
        if pruner is not None:
            counter.pruner = pruner

    @property
    def root(self):
        return self.counter.root

    def context_nodes(self):
        return self.counter.context_nodes(self.estimator.max_context)

    def prob(self, symbol):
        """The probability that the next symbol is symbol."""
        return self.estimator.prob_from_context_nodes(self.context_nodes(), symbol)

    def next_distribution(self, symbols):
        """The probability of each of symbols being the next symbol."""
        return self.estimator.probs_from_context_nodes(self.context_nodes(), list(symbols))

    def update(self, symbol):
        self.counter.update(symbol)

    def process(self, seq):
        """Predict each symbol of seq and then count it. Returns the list of
        probabilities given to the symbols."""
        counter = self.counter
        prob_fn = self.estimator.prob_from_context_nodes
        max_context = self.estimator.max_context
        probs = []
        for symbol in seq:
            probs.append(prob_fn(counter.context_nodes(max_context), symbol))
            counter.update(symbol)
        return probs

    #the batch (train, then test) interface, see MarkovModel

    def train(self, seq):
        """Count every symbol of seq, without predicting them."""
        update = self.counter.update
        for symbol in seq:
            update(symbol)

    def calc_probs(self, seq):
        """The probability of each symbol of seq given the symbols of seq
        before it, without learning anything."""
        return self.estimator.calc_probs(seq)

    def distribution(self, seq, end, symbols):
        """The probability of each of symbols coming after seq[:end]."""
        context_nodes = matching_context_nodes(self.root, seq, end, self.estimator.max_context)
        return self.estimator.probs_from_context_nodes(context_nodes, list(symbols))

    def stats(self):
        stats = {"nodes": self.counter.n_nodes}
        if self.counter.pools is not None:
            stats.update(self.counter.pools.stats())
        return stats

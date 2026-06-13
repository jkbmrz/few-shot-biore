from itertools import combinations
from collections import defaultdict


def k_entity_subsets(entity_ids, k):
    """
    Returns k-sized subsets such that every pair of entity_ids is covered
    at least once.
    """

    ids = list(entity_ids)
    n = len(ids)

    if n == 0:
        return []
    if n == 1:
        raise ValueError("n cannot be 1.")
    if k < 2:
        raise ValueError("k must be at least 2.")
    if k > n:
        k = n

    return fast_greedy_pair_cover(ids, k)


def fast_greedy_pair_cover(elements, k):
    """
    Greedy pair-cover construction without enumerating all k-subsets.

    Builds unordered element pairs once via combinations(elements, 2). For k == 2,
    returns that list (same values as itertools.combinations — tuples of length 2);
    for k > 2, runs the greedy cover on the same pair set. Not guaranteed minimal for
    k > 2, but scalable.
    """

    pairs = list(combinations(elements, 2))
    if k == 2:
        return pairs

    uncovered = {frozenset(p) for p in pairs}
    result = []

    while uncovered:
        # Build graph of currently uncovered pairs
        neighbors = defaultdict(set)
        degree = defaultdict(int)

        for pair in uncovered:
            a, b = tuple(pair)
            neighbors[a].add(b)
            neighbors[b].add(a)
            degree[a] += 1
            degree[b] += 1

        # Start with highest-degree entity
        subset = [max(degree, key=degree.get)]

        # Add entities that cover the most currently uncovered pairs
        while len(subset) < k:
            best = None
            best_gain = -1

            for candidate in elements:
                if candidate in subset:
                    continue

                gain = sum(
                    frozenset((candidate, existing)) in uncovered for existing in subset
                )

                if gain > best_gain:
                    best = candidate
                    best_gain = gain

            subset.append(best)

        subset = list(subset)
        result.append(subset)

        # Mark covered pairs
        for pair in combinations(subset, 2):
            uncovered.discard(frozenset(pair))

    return result

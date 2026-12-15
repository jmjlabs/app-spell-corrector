from __future__ import annotations

ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def damerau_levenshtein(source: str, target: str) -> int:
    """
    Computes Optimal String Alignment / Restricted Damerau-Levenshtein edit distance
    counting insertions, deletions, substitutions, and adjacent transpositions as 1.
    """
    if source == target:
        return 0
    m = len(source)
    n = len(target)
    if m == 0:
        return n
    if n == 0:
        return m

    prev2 = list(range(n + 1))
    prev1 = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        sc = source[i - 1]
        for j in range(1, n + 1):
            tc = target[j - 1]
            cost = 0 if sc == tc else 1
            best = min(
                prev1[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev1[j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and sc == target[j - 2] and source[i - 2] == tc:
                best = min(best, prev2[j - 2] + 1)  # adjacent transposition
            curr[j] = best

        prev2, prev1, curr = prev1, curr, prev2

    return prev1[n]


def edits_distance_one(word: str) -> set[str]:
    """Generates all strings 1 Damerau-Levenshtein edit away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [left + right[1:] for left, right in splits if right]
    transposes = [
        left + right[1] + right[0] + right[2:]
        for left, right in splits
        if len(right) > 1
    ]
    replaces = [
        left + ch + right[1:] for left, right in splits if right for ch in ALPHABET
    ]
    inserts = [left + ch + right for left, right in splits for ch in ALPHABET]
    return set(deletes + transposes + replaces + inserts)


def generate_delete_keys(word: str, max_distance: int = 2) -> set[str]:
    """
    SymSpell symmetric delete key generator: produces all substrings formed by
    deleting 0..max_distance characters from `word` in O(L^max_distance).
    """
    results: set[str] = {word}
    frontier: set[str] = {word}

    for _ in range(max_distance):
        next_frontier: set[str] = set()
        for item in frontier:
            if len(item) <= 1:
                continue
            for idx in range(len(item)):
                deleted = item[:idx] + item[idx + 1 :]
                if deleted not in results:
                    results.add(deleted)
                    next_frontier.add(deleted)
        frontier = next_frontier

    return results

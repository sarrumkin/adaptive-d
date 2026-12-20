"""Partial feedback for greedy heads restricting a common ordered score vector.

This reference uses sets for readability. A runtime can precompute containment
for each head pair and one membership bit mask per token. None means unknown.
"""


def would_match(active, alternative, proposal, target):
    """Apply at one verified position reached by both heads on the same prefix."""
    if target not in alternative:
        return False
    if proposal == target:
        return True if alternative <= active else None
    if target in active and proposal in alternative:
        # The same competitor beat target in the active set.
        return False
    return None


def accepted_bounds(active, alternative, verified, k=2):
    """Bounds on accepted drafts, excluding correction and bonus.

    verified contains (proposal, greedy target) only for positions checked
    on the true path, ending at the first rejection or K. k is the effective
    number of draftable positions after accounting for a known EOS or cap.
    """
    if not 0 <= len(verified) <= k:
        raise ValueError("Invalid verified length")
    for j, (proposal, target) in enumerate(verified):
        if proposal not in active:
            raise ValueError("Active proposal absent from active head")
        match = would_match(active, alternative, proposal, target)
        if match is False:
            return j, j
        if match is None:
            return j, k
    return len(verified), k

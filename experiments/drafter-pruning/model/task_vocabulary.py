"""Select DSpark output rows for a task from reference and greedy training counts."""
import numpy as np


def rank_tokens(reference_counts, teacher_counts, budget=8192, forced=(124895, 124900)):
    references = np.asarray(reference_counts)
    teacher = np.asarray(teacher_counts)
    if references.ndim != 1 or references.shape != teacher.shape:
        raise ValueError("Expected two vocabulary-sized count vectors")
    for counts in (references, teacher):
        if counts.dtype.kind not in "iu" or counts.min() < 0 or counts.sum() == 0:
            raise ValueError("Expected nonnegative integer counts with positive mass")
    if len(set(forced)) != len(forced) or any(i < 0 or i >= references.size for i in forced):
        raise ValueError("Invalid mandatory token IDs")
    if not len(forced) <= budget <= references.size:
        raise ValueError("Invalid vocabulary budget")
    score = .7 * references / references.sum() + .3 * teacher / teacher.sum()
    order = np.lexsort((np.arange(score.size), -score))
    mandatory = set(forced)
    return list(forced) + [int(i) for i in order if i not in mandatory][:budget-len(forced)]

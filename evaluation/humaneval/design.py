"""One fixed order per block, reversed on the second pass."""
from .panel import BLOCKS

METHODS = ("ar", "ngram-2-4", "dspark-3", "dflash2-4", "eagle3-1", "fr32", "python", "once", "round")


def schedule(methods=METHODS):
    for rep in range(2):
        for block in range(BLOCKS):
            shift = block * len(methods) // BLOCKS
            order = methods[shift:] + methods[:shift]
            for mode in reversed(order) if rep else order:
                yield "humaneval", rep, block, mode

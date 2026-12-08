"""Discrete layer budgets for one frozen ordering per layer."""
import heapq

import numpy as np


def allocate(marginal_scores, budget, anchors=(), minimum=1):
    """Allocate integer units with a deterministic, nested greedy schedule.

    One unit denotes one head per group or one coordinate per group. Scores
    summarize a layer's next prefix unit across groups. They are marginal
    priorities, so this schedule does not optimize an arbitrary task loss.
    """
    scores = [np.asarray(row) for row in marginal_scores]
    if not scores or type(minimum) is not int or minimum < 1 or type(budget) is not int:
        raise ValueError("expected layers and positive integer minimum and budget")
    if any(row.ndim != 1 or len(row) < minimum or not np.isfinite(row).all() for row in scores):
        raise ValueError("invalid layer marginal scores")
    anchors = set(anchors)
    if any(type(layer) is not int or not 0 <= layer < len(scores) for layer in anchors):
        raise ValueError("invalid anchor layer")
    sizes = [len(row) if layer in anchors else minimum for layer, row in enumerate(scores)]
    if not sum(sizes) <= budget <= sum(map(len, scores)):
        raise ValueError("unattainable budget with the requested anchors")
    heap = [(-float(row[size]), layer)
            for layer, (row, size) in enumerate(zip(scores, sizes)) if size < len(row)]
    heapq.heapify(heap)
    for _ in range(budget - sum(sizes)):
        _, layer = heapq.heappop(heap)
        sizes[layer] += 1
        if sizes[layer] < len(scores[layer]):
            heapq.heappush(heap, (-float(scores[layer][sizes[layer]]), layer))
    return tuple(sizes)

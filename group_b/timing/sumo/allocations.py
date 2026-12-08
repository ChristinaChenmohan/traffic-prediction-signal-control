"""Generate integer green times within the experimental signal budget."""

from itertools import product

import numpy as np


CYCLE_SECONDS = 180
MIN_GREEN = (20, 15, 20, 15)
MAX_GREEN = (48, 45, 52, 40)
GREEN_BUDGET = 126
BASE_ALLOCATION = (25, 45, 32, 24)


def feasible(allocation):
    return (
        len(allocation) == 4
        and sum(allocation) == GREEN_BUDGET
        and all(isinstance(value, int) and lower <= value <= upper
                for value, lower, upper in zip(allocation, MIN_GREEN, MAX_GREEN))
    )


def coarse_allocations():
    options = [sorted(set(range(low, high + 1, 5)) | {high})
               for low, high in zip(MIN_GREEN[:3], MAX_GREEN[:3])]
    candidates = [(*first, GREEN_BUDGET - sum(first)) for first in product(*options)]
    return [candidate for candidate in candidates if feasible(candidate)]


def training_allocations(count=15):
    """Spread SUMO training trials across the feasible region."""
    points = np.asarray(coarse_allocations(), dtype=int)
    picked = [BASE_ALLOCATION]
    distance = np.square(points - BASE_ALLOCATION).sum(axis=1)
    for _ in range(count - 1):
        point = points[int(distance.argmax())]
        picked.append(tuple(map(int, point)))
        distance = np.minimum(distance, np.square(points - point).sum(axis=1))
    return picked


def search_allocation(score):
    """Score broadly, then refine the best allocation with one-second transfers."""
    candidates = coarse_allocations()
    values = np.asarray(score(candidates))
    best = candidates[int(values.argmin())]
    cost = float(values.min())
    for _ in range(5):
        neighbors = []
        for source, target in product(range(4), repeat=2):
            if source == target:
                continue
            candidate = list(best)
            candidate[source] -= 1
            candidate[target] += 1
            if feasible(candidate):
                neighbors.append(tuple(candidate))
        if not neighbors:
            break
        values = np.asarray(score(neighbors))
        index = int(values.argmin())
        if values[index] >= cost:
            break
        best, cost = neighbors[index], float(values[index])
    return best

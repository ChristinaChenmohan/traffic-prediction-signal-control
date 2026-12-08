from sklearn.neighbors import KNeighborsRegressor
from ..training.data_and_metrics import standardized


def candidates(workers, continuous):
    grid = [dict(n_neighbors=k, weights=w) for k in (3, 5, 10, 20) for w in ("uniform", "distance")]
    return [
        (params, standardized(KNeighborsRegressor(n_jobs=workers, **params), continuous))
        for params in grid
    ]

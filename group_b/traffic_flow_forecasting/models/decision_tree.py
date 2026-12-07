from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor


def candidates(workers, continuous):
    grid = [dict(max_depth=d, min_samples_leaf=l) for d in (3, 5, 8) for l in (5, 20)]
    return [
        (params, MultiOutputRegressor(DecisionTreeRegressor(random_state=42, **params), n_jobs=workers))
        for params in grid
    ]

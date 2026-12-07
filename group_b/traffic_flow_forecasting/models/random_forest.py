from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor


def candidates(workers, continuous):
    grid = [
        dict(n_estimators=120, max_depth=d, min_samples_leaf=l, max_features=0.6)
        for d, l in ((6, 5), (12, 5), (None, 10))
    ]
    return [
        (
            params,
            MultiOutputRegressor(
                RandomForestRegressor(n_jobs=1, random_state=42, **params), n_jobs=workers
            ),
        )
        for params in grid
    ]

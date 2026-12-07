from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor


def build(workers, **params):
    return MultiOutputRegressor(
        XGBRegressor(
            objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=1, **params
        ),
        n_jobs=workers,
    )


def candidates(workers, continuous):
    grid = [dict(n_estimators=n, max_depth=d, learning_rate=0.05) for d in (2, 4, 6) for n in (80, 180)]
    return [(params, build(workers, **params)) for params in grid]

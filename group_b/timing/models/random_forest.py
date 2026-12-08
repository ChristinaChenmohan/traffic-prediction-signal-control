from sklearn.ensemble import RandomForestRegressor


def build():
    return RandomForestRegressor(
        n_estimators=140, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=1
    )

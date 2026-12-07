from xgboost import XGBRegressor


def build():
    return XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        tree_method="hist",
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
    )

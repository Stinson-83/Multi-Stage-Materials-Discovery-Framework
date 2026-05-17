from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

def train_system_model(X, y):
    model = GradientBoostingRegressor()

    scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    print(f"[System Model] CV R²: {scores.mean():.3f}")

    model.fit(X, y)
    return model
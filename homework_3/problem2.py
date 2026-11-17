from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).with_name("winequality-white.csv")
RANDOM_STATE = 2026


def search(model, grid, X_train, y_train, X_val, y_val):
    best_score = float("inf")
    best_params = None
    for params in ParameterGrid(grid):
        model.set_params(**params)
        model.fit(X_train, y_train)
        score = mean_squared_error(y_val, model.predict(X_val))
        if score < best_score:
            best_score = score
            best_params = params.copy()
    model.set_params(**best_params)
    model.fit(X_train, y_train)
    return best_params, best_score, model


def main():
    data = pd.read_csv(DATA_PATH, sep=";")
    X = data.drop(columns="quality")
    y = data["quality"]

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.125, random_state=RANDOM_STATE
    )

    models = {
        "Random forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=4),
            {
                "n_estimators": [5, 10, 20],
                "max_depth": [4, 6, 8],
                "min_samples_leaf": [1, 2, 4, 8, 16],
                "min_samples_split": [2, 5, 10, 20],
                "max_features": [0.5, 0.8, 1.0],
            },
        ),
        "KNN": (
            make_pipeline(StandardScaler(), KNeighborsRegressor(n_jobs=4)),
            {
                "kneighborsregressor__n_neighbors": list(range(1, 126)),
                "kneighborsregressor__weights": ["uniform", "distance"],
                "kneighborsregressor__p": [1, 2],
            },
        ),
    }

    print(f"Train: {len(y_train)}, validation: {len(y_val)}, test: {len(y_test)}", flush=True)
    for name, (model, grid) in models.items():
        print(f"Searching {name}: {len(ParameterGrid(grid))} combinations", flush=True)
        params, val_mse, fitted = search(model, grid, X_train, y_train, X_val, y_val)
        test_mse = mean_squared_error(y_test, fitted.predict(X_test))
        print(f"{name} best parameters: {params}", flush=True)
        print(f"{name} validation MSE: {val_mse:.6f}", flush=True)
        print(f"{name} test MSE: {test_mse:.6f}", flush=True)


if __name__ == "__main__":
    main()

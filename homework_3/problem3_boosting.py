from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
TREE_COUNTS = [1, 10, 100, 300, 1000]
RANDOM_STATE = 2026


def analyze_dataset(name):
    data = pd.read_csv(ROOT / f"{name}.csv", header=None)
    y = data.iloc[:, 0].astype(int)
    X = data.iloc[:, 1:]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    linear_model = LogisticRegression(max_iter=2000).fit(X_train, y_train)
    correlation = X_train.corrwith(y_train).abs().max()
    linear_error = np.mean(linear_model.predict(X_test) != y_test)
    print(f"{name}: max |feature-label correlation| = {correlation:.3f}, "
          f"logistic regression test error = {linear_error:.3f}")

    results = []
    for n_trees in TREE_COUNTS:
        model = GradientBoostingClassifier(
            n_estimators=n_trees, learning_rate=0.1,
            max_depth=3, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        train_prob = model.predict_proba(X_train)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        results.append({
            "dataset": name,
            "trees": n_trees,
            "train_error": np.mean(model.predict(X_train) != y_train),
            "test_error": np.mean(model.predict(X_test) != y_test),
            "train_log_loss": log_loss(y_train, train_prob),
            "test_log_loss": log_loss(y_test, test_prob),
        })

    result = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(result["trees"], result["train_log_loss"], "o-", label="Training")
    ax.plot(result["trees"], result["test_log_loss"], "s-", label="Test")
    ax.set_xscale("log")
    ax.set_xticks(TREE_COUNTS, [str(x) for x in TREE_COUNTS])
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Log loss")
    ax.set_title(name)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / f"{name}_boosting.png", dpi=200)
    plt.close(fig)
    return result


def main():
    results = pd.concat(
        [analyze_dataset(name) for name in ("dset0", "dset1")],
        ignore_index=True,
    )
    results.to_csv(ROOT / "problem3_results.csv", index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

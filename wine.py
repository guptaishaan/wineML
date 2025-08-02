"""
quick script to train a random‑forest on the white‑wine dataset,
see how well it does, and save the model.
run w 'python wine.py'
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split

# ---- config

WINE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-white.csv"
)
BEST_THRESHOLD = 0.50          # picked from precision/recall trade‑off
MODEL_PATH = "wine_rf.pkl"            # where the fitted model will be saved
RANDOM_STATE = 42
CV_FOLDS = 5


# ---- data stuff


def load_data(url=WINE_URL):
    """download dataset"""
    return pd.read_csv(url, sep=";")


def prepare_features(df):
    """make X, y (y = 1 if quality > 5)"""
    df = df.copy()
    df["Acceptability"] = (df["quality"] > 5).astype(int)
    X = df.drop(columns=["quality", "Acceptability"])
    y = df["Acceptability"]
    return X, y


# ---- model


def train_random_forest(X_train, y_train):
    """fit a random forest"""
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate(
    model,
    X_test,
    y_test,
    threshold=BEST_THRESHOLD,
):
    """print f1/roc + confusion matrix"""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- evaluation @ threshold={threshold:.2f} ---")
    print(f"f1 score   : {f1:.3f}")
    print(f"roc_auc    : {auc:.3f}")
    print("confusion matrix:\n", cm)

    return pd.Series(y_prob, index=y_test.index, name="probability")


def cross_val_auc(model, X_train, y_train, cv=CV_FOLDS):
    """cross‑val roc auc"""
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    print(f"cv roc_auc : {scores.mean():.3f} ± {scores.std():.3f}")


# ---- plots


def plot_roc(y_test, y_prob):
    """draw roc curve"""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label="Random Forest")
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Wine Acceptability")
    plt.legend()
    plt.show()


def partial_dependence_plots(
    model,
    X_test,
    features=("alcohol", "density"),
):
    """partial‑dependence for top features"""
    PartialDependenceDisplay.from_estimator(
        model,
        X_test,
        features=features,
        kind="average",
        n_cols=2,
    )
    plt.show()


# ---- save


def save_model(model, path=MODEL_PATH):
    """save model to disk"""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


# ---- main


def main():
    """everything in one go"""
    # 1. Load & split data ----------------------------------------------------
    X, y = prepare_features(load_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"class ratio train/test : "
        f"{y_train.mean():.3f} / {y_test.mean():.3f}"
    )

    # 2. Train model ----------------------------------------------------------
    rf = train_random_forest(X_train, y_train)

    # 3. Evaluate & diagnostics ----------------------------------------------
    y_prob = evaluate(rf, X_test, y_test)
    cross_val_auc(rf, X_train, y_train)
    partial_dependence_plots(rf, X_test)
    plot_roc(y_test, y_prob)

    # 4. Save artefacts -------------------------------------------------------
    save_model(rf)



main()
"""
Practical Assignment 5: Ensemble Learning and Performance Evaluation
Dataset: Breast Cancer Wisconsin (Diagnostic), built into scikit-learn
Methods: Voting, Stacking and AdaBoost
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)

sns.set_style("whitegrid")
RANDOM_STATE = 42


def base_models():
    """Return five diverse base classifiers."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "KNN": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=RANDOM_STATE
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        ),
        "Naive Bayes": GaussianNB(),
    }


def make_adaboost(base_estimator, n_estimators):
    """
    Support both newer scikit-learn (estimator=) and older versions (base_estimator=).
    """
    try:
        return AdaBoostClassifier(
            estimator=base_estimator,
            n_estimators=n_estimators,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        )
    except TypeError:
        return AdaBoostClassifier(
            base_estimator=base_estimator,
            n_estimators=n_estimators,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        )


def main():
    # 1. Load and explore dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    print("Shape:", X.shape)
    print("Classes:", dict(zip(data.target_names, np.bincount(y))))
    print("Missing values:", X.isnull().sum().sum())
    print(X.head())

    plt.figure(figsize=(4, 3))
    sns.countplot(x=y.map({0: "malignant", 1: "benign"}))
    plt.title("Class distribution")
    plt.tight_layout()
    plt.show()

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print("Train/test shapes:", X_train.shape, X_test.shape)

    # 3. Base classifiers
    models = base_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"{name:22s} test accuracy = {model.score(X_test, y_test):.4f}")

    # 4. Voting ensemble: hard and soft
    estimators = list(base_models().items())
    voting_hard = VotingClassifier(estimators=estimators, voting="hard")
    voting_soft = VotingClassifier(estimators=estimators, voting="soft")

    voting_hard.fit(X_train, y_train)
    voting_soft.fit(X_train, y_train)
    print("Hard Voting accuracy:", round(voting_hard.score(X_test, y_test), 4))
    print("Soft Voting accuracy:", round(voting_soft.score(X_test, y_test), 4))

    # 5. Stacking ensemble
    stacking = StackingClassifier(
        estimators=list(base_models().items()),
        final_estimator=LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
    )
    stacking.fit(X_train, y_train)
    print("Stacking accuracy:", round(stacking.score(X_test, y_test), 4))

    # 6. AdaBoost ensemble
    ada_stump = make_adaboost(DecisionTreeClassifier(max_depth=1), 200)
    ada_tree3 = make_adaboost(DecisionTreeClassifier(max_depth=3), 100)

    ada_stump.fit(X_train, y_train)
    ada_tree3.fit(X_train, y_train)

    print("AdaBoost (stump)   accuracy:", round(ada_stump.score(X_test, y_test), 4))
    print("AdaBoost (depth 3) accuracy:", round(ada_tree3.score(X_test, y_test), 4))

    # Effect of number of boosting rounds
    n_range = [1, 5, 10, 25, 50, 100, 150, 200]
    test_acc = []
    for n in n_range:
        model = make_adaboost(DecisionTreeClassifier(max_depth=1), n)
        model.fit(X_train, y_train)
        test_acc.append(accuracy_score(y_test, model.predict(X_test)))

    plt.figure(figsize=(7, 4))
    plt.plot(n_range, test_acc, marker="o")
    plt.xlabel("n_estimators")
    plt.ylabel("Test accuracy")
    plt.title("AdaBoost: accuracy vs. boosting rounds")
    plt.tight_layout()
    plt.show()

    # 7. Performance comparison
    all_models = {
        **base_models(),
        "Voting (Hard)": VotingClassifier(
            estimators=list(base_models().items()), voting="hard"
        ),
        "Voting (Soft)": VotingClassifier(
            estimators=list(base_models().items()), voting="soft"
        ),
        "Stacking": StackingClassifier(
            estimators=list(base_models().items()),
            final_estimator=LogisticRegression(
                max_iter=1000, random_state=RANDOM_STATE
            ),
            cv=5,
            stack_method="predict_proba",
            passthrough=False,
        ),
        "AdaBoost (stump)": make_adaboost(DecisionTreeClassifier(max_depth=1), 200),
        "AdaBoost (depth 3)": make_adaboost(DecisionTreeClassifier(max_depth=3), 100),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, preds = [], {}, {}

    for name, model in all_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Hard voting has no predict_proba; use predicted labels as its score.
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = y_pred

        cv = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_score),
            "CV Acc (mean)": cv.mean(),
            "CV Acc (std)": cv.std(),
        })
        fitted[name] = model
        preds[name] = (y_pred, y_score)

    results = pd.DataFrame(rows).set_index("Model").round(4)
    results = results.sort_values("F1-score", ascending=False)
    print("\nPerformance comparison:\n", results)

    ax = results[
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ].plot(kind="bar", figsize=(13, 5))
    ax.set_ylim(0.88, 1.01)
    plt.xticks(rotation=35, ha="right")
    plt.title("Base models vs. ensemble models")
    plt.ylabel("Score")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    # 8. ROC curves
    plt.figure(figsize=(7, 6))
    for name, (y_pred, y_score) in preds.items():
        if name == "Voting (Hard)":
            continue
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc_value = roc_auc_score(y_test, y_score)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_value:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # 9. Confusion matrices of ensemble models
    ensemble_names = [
        "Voting (Hard)", "Voting (Soft)", "Stacking",
        "AdaBoost (stump)", "AdaBoost (depth 3)"
    ]
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
    for ax, name in zip(axes, ensemble_names):
        sns.heatmap(
            confusion_matrix(y_test, preds[name][0]),
            annot=True,
            fmt="d",
            cbar=False,
            ax=ax,
            xticklabels=["Mal", "Ben"],
            yticklabels=["Mal", "Ben"],
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # 10. Best model and comparison with best base model
    best = results["F1-score"].idxmax()
    print("\nBest model by F1-score:", best)
    print(classification_report(
        y_test, preds[best][0], target_names=data.target_names
    ))

    base_names = list(base_models().keys())
    best_base = results.loc[base_names, "CV Acc (mean)"].idxmax()
    print(
        f"Best base model (CV): {best_base} -> "
        f"{results.loc[best_base, 'CV Acc (mean)']:.4f}"
    )

    for name in ensemble_names:
        difference = results.loc[name, "CV Acc (mean)"] - results.loc[
            best_base, "CV Acc (mean)"
        ]
        print(
            f"{name:20s} CV acc = {results.loc[name, 'CV Acc (mean)']:.4f} "
            f"(diff vs best base = {difference:+.4f})"
        )


if __name__ == "__main__":
    main()

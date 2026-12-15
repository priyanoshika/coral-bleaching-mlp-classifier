import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.inspection import permutation_importance

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "NOAA_int.csv"
MODEL_PATH = "prediction-model.pkl"
RANDOM_STATE = 42

FEATURE_COLS = [
    "Depth",
    "Storms",
    "HumanImpact",
    "Siltation",
    "Dynamite",
    "Poison",
    "Sewage",
    "Industrial",
    "Commercial",
]
TARGET_COL = "Bleaching"


# ---------------------------------------------------------------------------
# 2. Load & Clean Dataset
# ---------------------------------------------------------------------------
def load_and_clean_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, usecols=[TARGET_COL] + FEATURE_COLS)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().copy()

    for col in FEATURE_COLS:
        df[col] = df[col].astype(np.float64)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


# ---------------------------------------------------------------------------
# 3. Visualization Helpers
# ---------------------------------------------------------------------------
def plot_class_distribution(y_series: pd.Series, title: str) -> None:
    counts = y_series.value_counts().sort_index()
    colors = ["#3498db", "#e74c3c"]

    sns.set_style("whitegrid")
    plt.figure(figsize=(7, 5))
    bars = plt.bar(
        counts.index,
        counts.values,
        color=colors[: len(counts)],
        edgecolor="black",
        linewidth=1.2,
    )
    for bar in bars:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Bleaching (0 = Non-Bleaching, 1 = Bleaching)", fontsize=11)
    plt.ylabel("Count", fontsize=11)
    plt.xticks([0, 1], ["Non-Bleaching", "Bleaching"])
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion Matrix (SMOTE + MLP)") -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="coolwarm",
        xticklabels=["Non-Bleaching", "Bleaching"],
        yticklabels=["Non-Bleaching", "Bleaching"],
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_prob, auc_score: float) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="#2980b9", lw=2, label=f"MLP + SMOTE (AUC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], color="#e74c3c", linestyle="--", label="Random Guess")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_learning_curve(X_train: pd.DataFrame, y_train: pd.Series, epochs: int = 100) -> None:
    """
    Plots epoch-by-epoch train vs. validation accuracy using an internal
    stratified split carved from X_train so X_test remains untouched.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)

    # Apply SMOTE strictly to the inner training split
    smote = SMOTE(random_state=RANDOM_STATE)
    X_tr_res, y_tr_res = smote.fit_resample(X_tr_scaled, y_tr)

    mlp_curve = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=1,
        warm_start=True,
        random_state=RANDOM_STATE,
    )

    train_f1s, val_f1s = [], []
    for _ in range(epochs):
        mlp_curve.fit(X_tr_res, y_tr_res)
        train_f1s.append(f1_score(y_tr_res, mlp_curve.predict(X_tr_res), average="weighted"))
        val_f1s.append(f1_score(y_val, mlp_curve.predict(X_val_scaled), average="weighted"))

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, epochs + 1), train_f1s, label="Train Weighted F1 (SMOTE)", color="#2980b9")
    plt.plot(range(1, epochs + 1), val_f1s, label="Validation Weighted F1 (Original Dist.)", color="#e67e22")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted F1-Score")
    plt.title("Training vs. Validation Weighted F1 over Epochs", fontsize=13, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_permutation_importance(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    # Using f1_weighted instead of plain accuracy so feature impact reflects imbalanced classes
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_weighted",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {"Feature": X_test.columns, "Importance": perm.importances_mean}
    ).sort_values(by="Importance", ascending=False)

    print("\nPermutation Feature Importance (Scoring: Weighted F1):")
    print(importance_df.to_string(index=False))

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df,
        palette="viridis",
    )
    plt.xlabel("Mean Decrease in Weighted F1-Score")
    plt.ylabel("Feature")
    plt.title("Feature Importance (Permutation on Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()
    return importance_df


# ---------------------------------------------------------------------------
# 4. Main Training & Evaluation Flow
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    print(f"Dataset shape after cleaning: {df.shape}")
    print("Original class distribution:\n", y.value_counts())
    plot_class_distribution(y, "Original Class Distribution (Bleaching vs. Non-Bleaching)")

    # Stratified split keeps the exact minority/majority ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # --- Baseline Pipeline (Scaled, No SMOTE) for fair comparison ---
    baseline_pipeline = SklearnPipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=300,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    baseline_pipeline.fit(X_train, y_train)
    base_pred = baseline_pipeline.predict(X_test)
    base_prob = baseline_pipeline.predict_proba(X_test)[:, 1]

    print("\n=== Baseline Model (StandardScaler + MLP, No Resampling) ===")
    print(f"Accuracy:    {accuracy_score(y_test, base_pred):.4f}")
    print(f"Weighted F1: {f1_score(y_test, base_pred, average='weighted'):.4f}")
    print(f"Macro F1:    {f1_score(y_test, base_pred, average='macro'):.4f}")
    print(f"ROC-AUC:     {roc_auc_score(y_test, base_prob):.4f}")
    print(classification_report(y_test, base_pred))

   # --- Final Pipeline (StandardScaler + Training-Only SMOTE + MLP) ---
    smote_pipeline = ImbPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=500,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # 5-fold Stratified Cross-Validation (SMOTE runs strictly inside each training fold)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 5-fold Stratified Cross-Validation (SMOTE runs strictly inside each training fold)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        smote_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_weighted", "f1_macro", "roc_auc"],
    )
    print("\n=== 5-Fold Stratified CV (StandardScaler + SMOTE + MLP) ===")
    for metric in ["test_accuracy", "test_f1_weighted", "test_f1_macro", "test_roc_auc"]:
        print(f"{metric.replace('test_', '').upper():12s}: {cv_scores[metric].mean():.4f} +/- {cv_scores[metric].std():.4f}")

    # Fit final pipeline on full training set and evaluate on held-out test set
    smote_pipeline.fit(X_train, y_train)
    y_pred = smote_pipeline.predict(X_test)
    y_prob = smote_pipeline.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_prob)

    print("\n=== Final Test Set Results (StandardScaler + SMOTE + MLP) ===")
    print(f"Accuracy:    {accuracy_score(y_test, y_pred):.4f}")
    print(f"Weighted F1: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"Macro F1:    {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"ROC-AUC:     {auc_score:.4f}")
    print(classification_report(y_test, y_pred))

    # Export a pure scikit-learn inference pipeline (scaler + trained MLP) so Flask
    # scales new inputs identically without needing imbalanced-learn at inference time.
    inference_pipeline = SklearnPipeline(
        steps=[
            ("scaler", smote_pipeline.named_steps["scaler"]),
            ("mlp", smote_pipeline.named_steps["mlp"]),
        ]
    )
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(inference_pipeline, f)
    print(f"Saved Flask-ready inference pipeline to '{MODEL_PATH}'.")

    # Sanity-check loaded model on a sample input
    with open(MODEL_PATH, "rb") as f:
        loaded_model = pickle.load(f)

    sample = pd.DataFrame([[10.5, 2, 0, 1, 1, 0, 1, 1, 0]], columns=FEATURE_COLS)
    sample_pred = loaded_model.predict(sample)[0]
    sample_prob = loaded_model.predict_proba(sample)[0, 1]
    label = "Bleaching Risk Detected" if sample_pred == 1 else "No Bleaching Risk"
    print(f"Sample prediction: {sample_pred} ({label}, probability={sample_prob:.2%})")

    # Diagnostic plots
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob, auc_score)
    plot_learning_curve(X_train, y_train, epochs=100)
    plot_permutation_importance(inference_pipeline, X_test, y_test)


if __name__ == "__main__":
    main()
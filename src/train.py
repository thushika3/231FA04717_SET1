
import argparse
import json
import joblib
import matplotlib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from src.preprocessing import (
    load_data,
    preprocess_data,
    make_preprocessor,
    LABELS
)


# ==========================================
# 1. Define classification models
# ==========================================

MODELS = {

    "Logistic_Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# ==========================================
# 2. Train classification model
# ==========================================

def train_model(name, X_train, y_train):

    model = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", clone(MODELS[name]))
    ])

    model.fit(X_train, y_train)

    return model


# ==========================================
# 3. Evaluate model performance
# ==========================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    metrics = {

        "accuracy": accuracy_score(
            y_test, y_pred
        ),

        "macro_precision": precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )
    }

    return metrics


# ==========================================
# 4. Generate and display confusion matrix
# ==========================================

def save_confusion(
    model,
    X_test,
    y_test,
    name,
    show=False
):

    Path("outputs").mkdir(exist_ok=True)

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        zero_division=0
    ))

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    ax.set_title(
        f"{name.replace('_', ' ')} - Confusion Matrix",
        fontsize=15
    )

    ax.set_xlabel("Predicted Price Band")
    ax.set_ylabel("Actual Price Band")

    fig.tight_layout()

    path = Path("outputs") / f"{name}_confusion.png"

    # Save confusion matrix as image
    fig.savefig(path, dpi=150)

    print(f"Confusion matrix saved: {path}")

    # Display graph when --show is provided
    if show:
        plt.show()

    plt.close(fig)

    return path


# ==========================================
# 5. MLflow experiment tracking
# ==========================================

def log_run(name, model, metrics, path):

    import mlflow
    import mlflow.sklearn

    mlflow.set_experiment(
        "Used_Car_Price_Classification"
    )

    with mlflow.start_run(run_name=name):

        mlflow.log_params(
            model.named_steps["classifier"].get_params()
        )

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(str(path))

        mlflow.sklearn.log_model(
            model,
            artifact_path="model"
        )

        print(f"MLflow run completed: {name}")


# ==========================================
# 6. Select and save best model
# ==========================================

def save_results(models, results):

    best = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    # Save best model with preprocessing
    joblib.dump(
        models[best],
        "models/best_model.pkl"
    )

    report = {
        "models": results,
        "best_model": best
    }

    Path("outputs/metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL PERFORMANCE COMPARISON")
    print("=" * 65)

    print(
        f"{'Model':<23}"
        f"{'Accuracy':<11}"
        f"{'Precision':<11}"
        f"{'Recall':<10}"
        f"{'F1 Score':<10}"
    )

    print("-" * 65)

    for name, metrics in results.items():

        print(
            f"{name:<23}"
            f"{metrics['accuracy']:<11.4f}"
            f"{metrics['macro_precision']:<11.4f}"
            f"{metrics['macro_recall']:<10.4f}"
            f"{metrics['macro_f1']:<10.4f}"
        )

    print("=" * 65)

    print("\nBest Model:", best)

    print(
        "Best Model Accuracy:",
        round(results[best]["accuracy"] * 100, 2),
        "%"
    )

    print(
        "Best Model Macro F1:",
        round(results[best]["macro_f1"] * 100, 2),
        "%"
    )

    print("\nModel saved: models/best_model.pkl")
    print("Metrics saved: outputs/metrics.json")

    return report


# ==========================================
# 7. Main training function
# ==========================================

def run_training(track=True, show=False):

    Path("outputs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    print("=" * 65)
    print("USED CAR PRICE CLASSIFICATION")
    print("=" * 65)

    # Load dataset
    df = load_data()

    print("\nDataset Shape:", df.shape)

    # Preprocessing and train-test split
    X_train, X_test, y_train, y_test = preprocess_data(df)

    print("Training Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    models = {}
    results = {}

    for name in MODELS:

        print("\n" + "=" * 65)
        print("Training Model:", name)
        print("=" * 65)

        # Train model
        model = train_model(
            name,
            X_train,
            y_train
        )

        # Evaluate model
        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        print("\nEvaluation Metrics:")

        for metric, value in metrics.items():

            print(
                f"{metric}: {value:.4f} "
                f"({value * 100:.2f}%)"
            )

        # Generate confusion matrix
        path = save_confusion(
            model,
            X_test,
            y_test,
            name,
            show=show
        )

        # Log MLflow experiment
        if track:
            log_run(
                name,
                model,
                metrics,
                path
            )

        models[name] = model
        results[name] = metrics

    # Select best model
    return save_results(models, results)


# ==========================================
# 8. Execute program
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow experiment tracking"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display confusion matrix graphs"
    )

    args = parser.parse_args()

    # Non-interactive backend for automation
    if not args.show:
        plt.switch_backend("Agg")

    run_training(
        track=not args.no_mlflow,
        show=args.show
    )

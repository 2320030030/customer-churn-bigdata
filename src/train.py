import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from preprocess import preprocess_data


def train_model():
    """Train the churn classifier, report held-out metrics, and save artifacts."""
    # Load and preprocess the training data. The preprocessing function reads
    # data/churn.csv when called without a dataframe.
    df = preprocess_data()

    if "Churn" not in df.columns:
        raise ValueError("Training data must contain a 'Churn' target column.")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    if y.nunique() < 2:
        raise ValueError("The Churn target must contain at least two classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nModel evaluation (held-out test set)")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(
        f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}"
    )
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Save the fitted model and the exact feature order expected at inference.
    joblib.dump(model, "model.pkl")
    joblib.dump(list(X.columns), "features.pkl")
    print("\nModel and feature names saved to the repository root.")


if __name__ == "__main__":
    train_model()

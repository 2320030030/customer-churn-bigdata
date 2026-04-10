from preprocess import preprocess_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def train_model():
    df = preprocess_data(df)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # 🔥 Save feature names
    joblib.dump(list(X.columns), "features.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))

    joblib.dump(model, "model.pkl")
    print("Model and features saved")

if __name__ == "__main__":
    train_model()

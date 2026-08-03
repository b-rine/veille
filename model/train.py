import pathlib

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = pathlib.Path(__file__).parent.parent / "models" / "iris" / "model.pkl"


def train():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    joblib.dump(clf, MODEL_PATH)
    print(f"Trained RandomForestClassifier — test accuracy: {accuracy:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()

import pathlib

import joblib
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

MODEL_PATH = pathlib.Path(__file__).parent.parent / "models" / "diabetes" / "model.pkl"


def train():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data, diabetes.target, test_size=0.2, random_state=42
    )
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, y_train)
    r2 = reg.score(X_test, y_test)
    joblib.dump(reg, MODEL_PATH)
    print(f"Trained RandomForestRegressor — test R^2: {r2:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def train_model():
    # Load preprocessed data
    data = pd.read_csv("../dataset/SAML-D.csv")

    X = data[['Amount']]
    y = data['Is_laundering']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print("Model Accuracy:", acc)

    joblib.dump(model, "aml_model.pkl")
    print("Model saved as aml_model.pkl")

def load_model():
    return joblib.load("aml_model.pkl")

if __name__ == "__main__":
    train_model()

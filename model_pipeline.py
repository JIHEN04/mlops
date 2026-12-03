import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration MLflow ---
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("churn_prediction")


def prepare_data(data_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie et encode les données, puis les sépare en train/test.

    Retourne : x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(data_path)

    # Nettoyage : suppression des doublons et des valeurs manquantes
    df = df.drop_duplicates().dropna()

    # Encodage de la colonne Gender (Female=0, Male=1)
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Suppression des colonnes inutiles pour la prédiction
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Geography"])

    x = df.drop(columns=["Exited"])
    y = df["Exited"]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42, max_depth=None):
    """Entraîne un RandomForestClassifier, le suit avec MLflow et le retourne."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )

    with mlflow.start_run() as run:
        # Hyperparamètres
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # Entraînement + métrique d'entraînement
        model.fit(x_train, y_train)
        mlflow.log_metric("train_accuracy", model.score(x_train, y_train))

        # Enregistrement du modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle",
        )

        # Artefact : fichier texte avec les paramètres
        with open("params.txt", "w") as f:
            f.write(f"n_estimators={n_estimators}\n")
            f.write(f"max_depth={max_depth}\n")
            f.write(f"random_state={random_state}\n")
        mlflow.log_artifact("params.txt")

        # On garde l'id du run pour logger l'accuracy de test ensuite
        model.run_id = run.info.run_id

    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : affiche l'accuracy, la matrice de confusion et le rapport.

    Retourne l'accuracy.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))

    # Log de l'accuracy de test dans le run du modèle
    run_id = getattr(model, "run_id", None)
    if run_id:
        MlflowClient().log_metric(run_id, "accuracy", accuracy)

    return accuracy


def save_model(model, filename="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, filename)
    print(f"Modèle sauvegardé dans {filename}")


def load_model(filename="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(filename)
    print(f"Modèle chargé depuis {filename}")
    return model


FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
GENDER_MAP = {"Female": 0, "Male": 1}


def predict(model, features):
    """Prédit le churn d'un client à partir d'un dictionnaire de caractéristiques.

    Retourne : {"prediction": 0 ou 1, "probability": probabilité de départ}
    """
    missing = [c for c in FEATURE_COLUMNS if c not in features]
    if missing:
        raise ValueError(f"Caractéristiques manquantes : {missing}")

    row = dict(features)
    if row["Gender"] in GENDER_MAP:
        row["Gender"] = GENDER_MAP[row["Gender"]]

    x = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(x)[0])
    probability = float(model.predict_proba(x)[0][1])
    return {"prediction": prediction, "probability": round(probability, 4)}

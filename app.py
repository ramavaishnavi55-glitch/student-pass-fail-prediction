import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from pandas.api.types import is_numeric_dtype
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATASET_PATH = "StudentPerformanceFactors.csv"
PASS_MARK = 60

app = Flask(__name__)


def train_model():
    df = pd.read_csv(DATASET_PATH)

    for col in df.columns:
        if is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    df["Pass_Fail"] = np.where(df["Exam_Score"] >= PASS_MARK, 1, 0)
    df = df.drop("Exam_Score", axis=1)

    feature_columns = [col for col in df.columns if col != "Pass_Fail"]
    categorical_columns = [
        col for col in feature_columns if not is_numeric_dtype(df[col])
    ]
    numeric_columns = [col for col in feature_columns if is_numeric_dtype(df[col])]

    encoders = {}
    category_options = {}
    for col in categorical_columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        encoders[col] = encoder
        category_options[col] = list(encoder.classes_)

    numeric_defaults = {
        col: float(df[col].median()) for col in numeric_columns
    }

    X = df.drop("Pass_Fail", axis=1)
    y = df["Pass_Fail"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        ),
        "pass_count": int((y == 1).sum()),
        "fail_count": int((y == 0).sum()),
    }

    return {
        "model": model,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "encoders": encoders,
        "category_options": category_options,
        "numeric_defaults": numeric_defaults,
        "metrics": metrics,
    }


model_data = train_model()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    form_values = {}

    if request.method == "POST":
        row = {}

        for col in model_data["numeric_columns"]:
            value = request.form.get(col)
            row[col] = float(value) if value else model_data["numeric_defaults"][col]
            form_values[col] = row[col]

        for col in model_data["categorical_columns"]:
            value = request.form.get(col)
            encoder = model_data["encoders"][col]
            if value not in encoder.classes_:
                value = encoder.classes_[0]
            row[col] = int(encoder.transform([value])[0])
            form_values[col] = value

        input_df = pd.DataFrame([row], columns=model_data["feature_columns"])
        result = int(model_data["model"].predict(input_df)[0])
        probabilities = model_data["model"].predict_proba(input_df)[0]

        prediction = "PASS" if result == 1 else "FAIL"
        probability = round(float(probabilities[result]) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        feature_columns=model_data["feature_columns"],
        numeric_columns=model_data["numeric_columns"],
        categorical_columns=model_data["categorical_columns"],
        category_options=model_data["category_options"],
        numeric_defaults=model_data["numeric_defaults"],
        form_values=form_values,
        metrics=model_data["metrics"],
        pass_mark=PASS_MARK,
    )


if __name__ == "__main__":
    app.run(debug=True)

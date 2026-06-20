# Student Pass/Fail Prediction Web Application

This project is a complete Flask web application that predicts whether a student is likely to pass or fail using a Logistic Regression machine learning model. The model is trained with the `StudentPerformanceFactors.csv` dataset and uses academic, personal, and environmental student features for prediction.

## Project Objective

The goal of this project is to build a web-based machine learning application where a user can enter student details and receive a predicted result:

- `PASS`
- `FAIL`

The target variable is created from the `Exam_Score` column. A student is marked as pass when the exam score is greater than or equal to `60`. Otherwise, the student is marked as fail.

## Folder Structure

```text
mlproject8/
│
├── app.py
├── StudentData.py
├── StudentPerformanceFactors.csv
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

## Technologies Used

- Python
- Flask
- HTML
- CSS
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression

## Dataset Features

The dataset contains `6607` student records and `20` original columns. The model uses the following input features:

- `Hours_Studied`
- `Attendance`
- `Parental_Involvement`
- `Access_to_Resources`
- `Extracurricular_Activities`
- `Sleep_Hours`
- `Previous_Scores`
- `Motivation_Level`
- `Internet_Access`
- `Tutoring_Sessions`
- `Family_Income`
- `Teacher_Quality`
- `School_Type`
- `Peer_Influence`
- `Physical_Activity`
- `Learning_Disabilities`
- `Parental_Education_Level`
- `Distance_from_Home`
- `Gender`

The original `Exam_Score` column is used only to create the target column, `Pass_Fail`. After that, `Exam_Score` is removed from the training features to avoid data leakage.

## How The Code Works

The Flask application starts in `app.py`. When the application starts, it loads the dataset using `pd.read_csv("StudentPerformanceFactors.csv")`.

The program checks each column for missing values. Numeric columns are filled with the median value of that column. Categorical columns are filled with the most frequent value, also called the mode.

The target column is created with this logic:

```python
PASS_MARK = 60
df["Pass_Fail"] = np.where(df["Exam_Score"] >= PASS_MARK, 1, 0)
```

This means students with an exam score of `60` or above are labeled as pass, and students below `60` are labeled as fail.

After creating the target, the app removes `Exam_Score`:

```python
df = df.drop("Exam_Score", axis=1)
```

This is important because the model should learn from student factors, not directly from the final exam score.

Categorical columns are converted into numbers using `LabelEncoder`. This allows Logistic Regression to work with text-based values such as `High`, `Medium`, `Low`, `Male`, and `Female`.

The dataset is divided into `X` and `y`. The `X` variable contains all input features, and the `y` variable contains the pass/fail target.

The data is split into training and testing sets using:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The `stratify=y` setting keeps the pass/fail ratio similar in both training and testing data.

The model is trained using Logistic Regression:

```python
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

When a user submits the web form, Flask collects the input values, applies the same encoding process, sends the data to the trained model, and returns either `PASS` or `FAIL`.

## Model Performance

The Logistic Regression model achieved the following test performance:

```text
Accuracy: 99.32%

Confusion Matrix:
[[   8    6]
 [   3 1305]]
```

The classification report is:

```text
              precision    recall  f1-score   support

           0       0.73      0.57      0.64        14
           1       1.00      1.00      1.00      1308

    accuracy                           0.99      1322
   macro avg       0.86      0.78      0.82      1322
weighted avg       0.99      0.99      0.99      1322
```

The model has very high overall accuracy, but the dataset is imbalanced:

```text
Pass records: 6539
Fail records: 68
```

Because there are many more passing students than failing students, accuracy alone does not fully describe the model. The model predicts pass cases very well, but fail cases are harder because the dataset contains very few fail examples.

The confusion matrix means:

- `8` fail students were correctly predicted as fail.
- `6` fail students were incorrectly predicted as pass.
- `3` pass students were incorrectly predicted as fail.
- `1305` pass students were correctly predicted as pass.

## Web Application Features

- Loads and trains the Logistic Regression model automatically.
- Provides a browser-based form for student details.
- Uses dropdowns for categorical features.
- Uses number inputs for numeric features.
- Displays the predicted result as `PASS` or `FAIL`.
- Displays the model confidence percentage.
- Shows model accuracy, pass/fail counts, confusion matrix, and class scores.
- Uses a separate CSS file for styling.

## How To Run The Project

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Run the Flask app:

```bash
python app.py
```

Open this URL in your browser:

```text
http://127.0.0.1:5000
```

Make sure `StudentPerformanceFactors.csv` is in the same folder as `app.py`.

## Main Files

`app.py` contains the Flask routes, model training code, preprocessing logic, prediction logic, and performance metrics.

`templates/index.html` contains the web page structure and input form.

`static/style.css` contains the styling for the web application.

`StudentData.py` contains the original standalone machine learning script.

`StudentPerformanceFactors.csv` contains the dataset used for model training.

## Future Improvements

This project can be improved by using one-hot encoding instead of label encoding, balancing the dataset, saving the trained model with `pickle` or `joblib`, and testing other models such as Decision Tree, Random Forest, or Gradient Boosting.

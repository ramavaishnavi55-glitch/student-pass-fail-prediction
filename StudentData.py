# =====================================
# STEP 1: IMPORT LIBRARIES
# =====================================

import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# STEP 2: LOAD DATASET
# =====================================

df = pd.read_csv("StudentPerformanceFactors.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================
# STEP 3: HANDLE MISSING VALUES
# =====================================

for col in df.columns:
    if is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# =====================================
# STEP 4: CREATE PASS/FAIL TARGET
# =====================================

pass_mark = 60
df['Pass_Fail'] = np.where(df['Exam_Score'] >= pass_mark, 1, 0)

print("\nPass/Fail Counts:")
print(df['Pass_Fail'].value_counts())

# =====================================
# STEP 5: DROP EXAM_SCORE
# =====================================

df.drop('Exam_Score', axis=1, inplace=True)

# =====================================
# STEP 6: ENCODE CATEGORICAL COLUMNS
# =====================================

label_encoder = LabelEncoder()

for col in df.columns:
    if not is_numeric_dtype(df[col]):
        df[col] = label_encoder.fit_transform(df[col])

# =====================================
# STEP 7: DEFINE FEATURES AND TARGET
# =====================================

X = df.drop('Pass_Fail', axis=1)
y = df['Pass_Fail']

# =====================================
# STEP 8: TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# STEP 9: TRAIN LOGISTIC REGRESSION
# =====================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# =====================================
# STEP 10: MAKE PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# STEP 11: EVALUATE MODEL
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================================
# STEP 12: USER INPUT PREDICTION
# =====================================

print("\nModel Training Completed Successfully!")

# Example Prediction
sample = X.iloc[[0]]

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

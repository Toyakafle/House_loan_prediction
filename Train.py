# train.py
# Bank Loan Approval Prediction - Model Training Script

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

# -----------------------------
# 1. Load and Explore Data
# -----------------------------
df = pd.read_csv("./loan_data.csv")
print("Dataset loaded successfully.")
print(df.head())

# Identify target and features
target_col = "loan_status"  # Updated to match the dataset's target column

# Drop rows with missing values
df = df.dropna()

# -----------------------------
# 2. Feature Encoding
# -----------------------------
# Corrected categorical column names based on the actual dataset
categorical_cols = ['person_gender', 'person_education', 'person_home_ownership', 'loan_intent', 'previous_loan_defaults_on_file']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Encode target - this line is not needed as 'loan_status' is already numerical (0/1)
# df[target_col] = df[target_col].map({'Y': 1, 'N': 0})

# -----------------------------
# 3. Split Data
# -----------------------------
X = df.drop(target_col, axis=1)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 4. Scale Numeric Features
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 5. Train Models
# -----------------------------
print("Training Random Forest...")
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

print("Training SVM...")
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate Models
# -----------------------------
y_pred_rf = rf.predict(X_test)
y_pred_svm = svm.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

print("\nSVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# -----------------------------
# 7. Save Models and Preprocessor
# -----------------------------
joblib.dump(rf, "random_forest_model.pkl")
joblib.dump(svm, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save column names for encoding alignment in app.py
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("\nModels and preprocessor saved successfully.")

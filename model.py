import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("StudentsPerformance.csv")

# Create target column
df['result'] = (
    (
        df['math score'] +
        df['reading score'] +
        df['writing score']
    ) / 3 >= 50
).astype(int)

# Select columns
df = df[[
    'gender',
    'parental level of education',
    'lunch',
    'test preparation course',
    'math score',
    'reading score',
    'writing score',
    'result'
]]

# Convert categorical columns
df = pd.get_dummies(df, drop_first=True)

# Features and target
X = df.drop('result', axis=1)
y = df['result']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Base estimator
base_model = DecisionTreeClassifier(max_depth=2)

# AdaBoost Classifier
model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "adaboost_classifier.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("Model Saved Successfully!")
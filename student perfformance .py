# AI-Based Student Performance Prediction System
# Beginner-friendly demo using a small sample dataset and Decision Tree.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Sample data: replace/add records with your own anonymized data
data = {
    "attendance": [95, 80, 60, 72, 88, 55, 91, 67, 78, 49, 85, 63, 97, 70, 82, 58, 93, 76, 66, 89],
    "study_hours": [4, 3, 1, 2, 3, 1, 4, 2, 3, 1, 3, 2, 5, 2, 3, 1, 4, 2, 2, 4],
    "previous_marks": [88, 75, 45, 58, 80, 40, 90, 52, 70, 35, 78, 49, 95, 60, 73, 42, 92, 65, 55, 84],
    "result": ["Pass", "Pass", "Fail", "Pass", "Pass", "Fail", "Pass", "Fail", "Pass", "Fail",
               "Pass", "Fail", "Pass", "Pass", "Pass", "Fail", "Pass", "Pass", "Fail", "Pass"]
}

df = pd.DataFrame(data)
X = df[["attendance", "study_hours", "previous_marks"]]
y = df["result"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train the model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
print("Demo accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

# Take input from a user
print("\nEnter student details:")
attendance = float(input("Attendance percentage (0-100): "))
study_hours = float(input("Study hours per day: "))
previous_marks = float(input("Previous marks (0-100): "))

new_student = pd.DataFrame([{
    "attendance": attendance,
    "study_hours": study_hours,
    "previous_marks": previous_marks
}])

result = model.predict(new_student)[0]
print("Predicted performance:", result)

if result == "Fail":
    print("Suggestion: provide academic support and a study plan.")
else:
    print("Suggestion: continue regular study and revision.")

print("\nNote: This is an educational demo with a tiny synthetic dataset.")
print("Do not use it for real student decisions; use validated, consented data.")
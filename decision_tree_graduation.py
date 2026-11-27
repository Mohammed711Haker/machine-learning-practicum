from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# Training Data
# =========================
X = [
    [5, 90],
    [1, 50],
    [3, 70],
    [6, 95],
    [2, 60],
    [4, 80],
    [7, 98],
    [1, 40]
]

y = [1, 0, 1, 1, 0, 1, 1, 0]

# =========================
# Create Model
# =========================
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3
)

model.fit(X, y)

# =========================
# Test Data
# =========================
X_test = [
    [5, 90],
    [2, 55],
    [6, 96]
]

y_true = [1, 0, 1]
y_pred = model.predict(X_test)

# =========================
# Evaluation
# =========================
print("\n" + "="*40)
print("        📊 MODEL EVALUATION")
print("="*40)

accuracy = accuracy_score(y_true, y_pred)
print(f"\n✅ Accuracy: {accuracy:.2f}")

print("\n📌 Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
for row in cm:
    print("   ", row)

print("\n📄 Classification Report:")
print(classification_report(y_true, y_pred))

print("="*40)

# =========================
# User Input
# =========================
print("\n🎯 Enter Your Data")
print("-"*30)

study = float(input("📘 Study hours per day: "))
attendance = float(input("📅 Attendance (%): "))

# Prediction
result = model.predict([[study, attendance]])
probability = model.predict_proba([[study, attendance]])

print("\n" + "="*40)
print("        🔍 PREDICTION RESULT")
print("="*40)

print(f"\n📊 Probability: {probability}")

if result[0] == 1:
    print("\n🎉 Result: Graduate On Time")
else:
    print("\n⚠️ Result: Not Graduate On Time")

print("="*40)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay
)

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Define classification models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000)
    ),
    "KNN": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)
    ),
    "Decision Tree": DecisionTreeClassifier(
        criterion="gini", max_depth=4, random_state=42
    ),
    "SVM": make_pipeline(
        StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)
    ),
    "Gaussian Naive Bayes": GaussianNB()
}

results = []
trained_models = {}

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })
    trained_models[name] = model

# Display comparison table
results_df = pd.DataFrame(results).set_index("Model")
print("MODEL PERFORMANCE COMPARISON")
print(results_df.round(4))

# Display detailed metrics for a preselected reference model
report_name = "Logistic Regression"
report_model = trained_models[report_name]
report_pred = report_model.predict(X_test)

print("\nDetailed report for:", report_name)
print("\nClassification Report:")
print(classification_report(y_test, report_pred, target_names=data.target_names))

# Confusion matrix for the reference model
cm = confusion_matrix(y_test, report_pred)
print("\nConfusion Matrix:\n", cm)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=data.target_names
).plot(cmap="Blues")
plt.title(f"Confusion Matrix – {report_name}")
plt.tight_layout()
plt.show()

# ROC curves for all models
plt.figure(figsize=(8, 6))
ax = plt.gca()
for name, model in trained_models.items():
    RocCurveDisplay.from_estimator(
        model, X_test, y_test, name=name, ax=ax
    )
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()

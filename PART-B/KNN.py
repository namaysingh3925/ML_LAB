import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split dataset
from sklearn.model_selection import train_test_split, cross_val_score
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Compare K values using cross-validation on training data only
k_values = range(1, 16)
cv_accuracies = []

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
for k in k_values:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, metric="euclidean"))
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    cv_accuracies.append(scores.mean())

best_k = list(k_values)[cv_accuracies.index(max(cv_accuracies))]
print("Best K selected using 5-fold cross-validation:", best_k)
print("Best cross-validation accuracy:", max(cv_accuracies))

# Train final KNN model using the selected K
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
print("\nActual values:\n", y_test)
print("\nPredicted values:\n", y_pred)
print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("KNN Confusion Matrix")
plt.tight_layout()
plt.show()

# Plot cross-validation accuracy for different K values
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), cv_accuracies, marker="o")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean 5-Fold Cross-Validation Accuracy")
plt.title("KNN Cross-Validation Accuracy for Different K Values")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.show()

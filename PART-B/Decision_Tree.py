import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Entropy criterion
from sklearn.tree import DecisionTreeClassifier, plot_tree
entropy_model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
entropy_model.fit(X_train, y_train)
entropy_pred = entropy_model.predict(X_test)

print("DECISION TREE – ENTROPY")
print("Accuracy:", accuracy_score(y_test, entropy_pred))
print("\nClassification Report:\n", classification_report(y_test, entropy_pred, target_names=iris.target_names))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, entropy_pred))

plt.figure(figsize=(16, 8))
plot_tree(entropy_model, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True, rounded=True)
plt.title("Decision Tree using Entropy"); plt.tight_layout(); plt.show()

# Gini criterion
gini_model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
gini_model.fit(X_train, y_train)
gini_pred = gini_model.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
print("\nDECISION TREE – GINI")
print("Accuracy:", accuracy_score(y_test, gini_pred))
print("\nClassification Report:\n", classification_report(y_test, gini_pred, target_names=iris.target_names))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, gini_pred))

plt.figure(figsize=(16, 8))
plot_tree(gini_model, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True, rounded=True)
plt.title("Decision Tree using Gini"); plt.tight_layout(); plt.show()

print("\nEntropy feature importance:", entropy_model.feature_importances_)
print("Gini feature importance:", gini_model.feature_importances_)

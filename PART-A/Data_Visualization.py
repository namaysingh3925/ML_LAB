import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

print("Shape:", df.shape)
print("\nFirst 5 records:\n", df.head())
print("\nStatistical summary:\n", df.describe())
print("\nMissing values:\n", df.isnull().sum())

plt.figure(figsize=(7, 5))
plt.hist(df["mean radius"], bins=20, edgecolor="black")
plt.xlabel("Mean Radius"); plt.ylabel("Frequency")
plt.title("Distribution of Mean Radius"); plt.tight_layout(); plt.show()

plt.figure(figsize=(7, 5))
sns.boxplot(x=df["mean area"])
plt.title("Boxplot of Mean Area"); plt.tight_layout(); plt.show()

plt.figure(figsize=(7, 5))
df["target"].value_counts().sort_index().plot(kind="bar")
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.title("Class Distribution"); plt.tight_layout(); plt.show()

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="mean radius", y="mean texture", hue="target")
plt.title("Mean Radius vs Mean Texture"); plt.tight_layout(); plt.show()

selected = df[["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness", "target"]]
plt.figure(figsize=(9, 6))
sns.heatmap(selected.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap"); plt.tight_layout(); plt.show()

sns.pairplot(df[["mean radius", "mean texture", "mean perimeter", "mean area", "target"]], hue="target")
plt.show()

import pandas as pd
from sklearn.datasets import load_wine

wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df["Class"] = wine.target

print("First 5 records:\n", df.head())
print("\nLast 5 records:\n", df.tail())

print("\nShape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData types:\n", df.dtypes)
print("\nDataset information:")
df.info()

print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate records:", df.duplicated().sum())

print("\nStatistical summary:\n", df.describe())
print("\nMean:\n", df.mean(numeric_only=True))
print("\nMedian:\n", df.median(numeric_only=True))
print("\nStandard deviation:\n", df.std(numeric_only=True))
print("\nMinimum:\n", df.min(numeric_only=True))
print("\nMaximum:\n", df.max(numeric_only=True))

print("\nClass frequency:\n", df["Class"].value_counts().sort_index())
print("\nUnique classes:", df["Class"].unique())
print("Number of unique classes:", df["Class"].nunique())


import pandas as pd
#import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

# Add a duplicate record for demonstration
df_duplicate = df.iloc[[0]]
df = pd.concat([df, df_duplicate], ignore_index=True)

# Insert missing values for demonstration
#df.loc[[5, 10, 20], "mean radius"] = np.nan
#df.loc[[7, 15], "mean texture"] = np.nan

print("Original shape:", df.shape)
print("\nMissing values before treatment:\n", df.isnull().sum()[df.isnull().sum() > 0])

X = df.drop(columns="target")
y = df["target"]

imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
print("\nMissing values after imputation:", X_imputed.isnull().sum().sum())

clean = X_imputed.copy()
clean["target"] = y
clean = clean.drop_duplicates()
X_clean = clean.drop(columns="target")

print("\nShape after duplicate removal:", clean.shape)
standard_scaler = StandardScaler()
X_standard = pd.DataFrame(standard_scaler.fit_transform(X_clean), columns=X_clean.columns)
print("\nStandardized data (first 5 rows):\n", X_standard.head())
print("\nStandardized means (first 5 columns):\n", X_standard.iloc[:, :5].mean().round(3))

minmax_scaler = MinMaxScaler()
X_minmax = pd.DataFrame(minmax_scaler.fit_transform(X_clean), columns=X_clean.columns)
print("\nMin-Max scaled data (first 5 rows):\n", X_minmax.head())
print("\nMin values:\n", X_minmax.min().head())
print("\nMax values:\n", X_minmax.max().head())

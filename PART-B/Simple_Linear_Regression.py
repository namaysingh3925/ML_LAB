import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("Advertising.csv")
df.columns = df.columns.str.strip()
print("First 5 records:\n", df.head())
print("Dataset shape:", df.shape)

# Simple Linear Regression: TV advertising -> Sales
X_simple = df[["TV"]]
y = df["sales"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_simple, y, test_size=0.20, random_state=42)

from sklearn.linear_model import LinearRegression
simple_model = LinearRegression()
simple_model.fit(X_train, y_train)
simple_pred = simple_model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print("\nSIMPLE LINEAR REGRESSION")
print("Intercept:", simple_model.intercept_)
print("Coefficient:", simple_model.coef_[0])
print("MAE:", mean_absolute_error(y_test, simple_pred))
print("MSE:", mean_squared_error(y_test, simple_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, simple_pred)))
print("R2 Score:", r2_score(y_test, simple_pred))

plt.figure(figsize=(7, 5))
plt.scatter(X_test["TV"], y_test, label="Actual")
plt.scatter(X_test["TV"], simple_pred, label="Predicted")
plt.xlabel("TV Advertising"); plt.ylabel("Sales")
plt.title("Simple Linear Regression"); plt.legend(); plt.tight_layout(); plt.show()

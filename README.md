# ML-LAB

Python machine learning lab exercises organized into data preprocessing/analysis (`PART-A`) and supervised/unsupervised ML algorithms (`PART-B`).

## Structure

### `PART-A/` — Data Preprocessing, Visualization & Dimensionality Reduction
- `Data_Collection,Data_Inspection_and _Statistical_Analysis_using_Pandas.py` — Data inspection and summary statistics using Pandas (`load_wine`)
- `Data_Cleaning,Missing_Value_Handling and Feature_Scaling_Techniques.py` — Missing value imputation, duplicate handling, `StandardScaler`, and `MinMaxScaler` (`load_breast_cancer`)
- `Data_Visualization.py` — Exploratory data visualization with Matplotlib and Seaborn (`load_breast_cancer`)
- `PCA.py` — Principal Component Analysis (`load_iris`)
- `LDA.py` — Linear Discriminant Analysis (`load_iris`)
- `Performance_Evaluation6.py` — Model comparison using accuracy, precision, recall, F1, confusion matrix, and ROC-AUC (`load_breast_cancer`)

### `PART-B/` — Machine Learning Algorithms
- `Simple_Linear_Regression.py` — Linear regression (`Advertising.csv`)
- `Logistic_Regression.py` — Logistic regression classification (`load_breast_cancer`)
- `KNN.py` — K-Nearest Neighbors with cross-validation (`load_iris`)
- `Decision_Tree.py` — Decision Tree classifier (`load_iris`)
- `Naive_Bayes_classification.py` — Gaussian Naive Bayes (`heart.csv`)
- `Support_Vector_Machine.py` — Support Vector Machine classifier (`load_breast_cancer`)
- `K-Means_Clustering.py` — K-Means clustering with elbow method and silhouette score (`load_iris`)

## Requirements

- Python 3.x
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

Run any script with Python:

```bash
python PART-A/PCA.py
```

> **Note:** `PART-B/Simple_Linear_Regression.py` and `PART-B/Naive_Bayes_classification.py` expect `Advertising.csv` and `heart.csv` in your current working directory, respectively.

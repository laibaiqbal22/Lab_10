import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print("Dataset rows:", len(df))
print("Train/test rows:", len(X_train), "/", len(X_test))

pre = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
model = Pipeline([("prepare", pre),
                  ("model", KNeighborsClassifier(n_neighbors=3))])
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, pred, zero_division=0), 3))
print("F1-score:", round(f1_score(y_test, pred, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 3))

print("False positive: the model predicts a customer will subscribe but they will not, so the bank wastes a call on them.")
print("False negative: the model predicts a customer will not subscribe but they would have, so the bank misses a real sale.")

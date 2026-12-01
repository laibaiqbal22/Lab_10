import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

pre = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])

results = {}
for depth in [4, 8]:
    model = Pipeline([("prepare", pre),
                      ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, prob)
    results[depth] = (f1, auc)
    print(f"\nDepth {depth}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
    print("Recall:", round(recall_score(y_test, pred, zero_division=0), 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(auc, 3))

print("\nComparison")
print("depth | F1-score | ROC-AUC")
for d, (f1, auc) in results.items():
    print(f"{d:5d} | {f1:8.3f} | {auc:7.3f}")

better = max(results, key=lambda d: results[d][0])
print(f"\nDepth {better} has the better test F1-score ({results[better][0]:.3f}).")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 60/20/20: hold out 20% test, then 25% of the remaining 80% = 20% validation
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
print("Train/Val/Test rows:", len(X_train), "/", len(X_val), "/", len(X_test))

def make_pipe(clf):
    pre = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prepare", pre), ("model", clf)])

candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})",
                       make_pipe(KNeighborsClassifier(n_neighbors=k))))
for d in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={d})",
                       make_pipe(DecisionTreeClassifier(max_depth=d, random_state=42))))

print("\nCandidate models and validation F1-scores:")
best_name, best_pipe, best_f1 = None, None, -1
for name, pipe in candidates:
    pipe.fit(X_train, y_train)
    f1 = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    print(f"{name}: {f1:.3f}")
    if f1 > best_f1:
        best_name, best_pipe, best_f1 = name, pipe, f1

print(f"\nChosen classifier: {best_name} (validation F1 = {best_f1:.3f})")

pred = best_pipe.predict(X_test)
prob = best_pipe.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, pred)
tn, fp, fn, tp = cm.ravel()
rec = recall_score(y_test, pred, zero_division=0)
print("\nFinal test results")
print("Confusion matrix:\n", cm)
print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
print("Recall:", round(rec, 3))
print("F1-score:", round(f1_score(y_test, pred, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 3))

print(f"\nConclusion: The chosen model produced {fn} false negatives, meaning it missed "
      f"{fn} of the {fn + tp} customers who actually subscribed. Its recall is {rec:.3f}, "
      f"so it finds only that share of real subscribers. Since the 'yes' class is rare, "
      f"a low recall means many potential sales are lost even if overall accuracy looks fine.")

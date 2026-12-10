import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from src.parser import extract_text
from src.scoring import score_resume

labels = pd.read_csv("data/labels.csv")
jd = extract_text("samples/jd_python.txt")
features = ["tfidf", "semantic", "skill_overlap", "role_fit"]

X = []
for name in labels["resume"]:
    r = score_resume(extract_text("samples/" + name), jd)
    X.append([r[f] for f in features])
X = np.array(X)
y = labels["relevant"].values

n_splits = min(5, int(y.sum()), int((y == 0).sum()))
clf = LogisticRegression(class_weight="balanced", max_iter=1000)
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
pred = (prob >= 0.5).astype(int)

print("Cross-validated results (%d folds):" % n_splits)
print("precision", round(precision_score(y, pred, zero_division=0), 2))
print("recall   ", round(recall_score(y, pred, zero_division=0), 2))
print("f1       ", round(f1_score(y, pred, zero_division=0), 2))
print("auc      ", round(roc_auc_score(y, prob), 2))

clf.fit(X, y)
print("\nLearned importance of each score:")
for f, c in zip(features, clf.coef_[0]):
    print(f"  {f:<14} {c:+.2f}")
joblib.dump(clf, "models/relevance_model.joblib")
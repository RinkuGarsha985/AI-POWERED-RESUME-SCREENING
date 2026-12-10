import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from src.parser import extract_text
from src.scoring import score_resume

labels = pd.read_csv("data/labels.csv")
jd = extract_text("samples/jd_python.txt")

methods = {"tfidf": {}, "semantic": {}, "skill_overlap": {}, "final": {}}
for name in labels["resume"]:
    r = score_resume(extract_text("samples/" + name), jd)
    for m in methods:
        methods[m][name] = r[m]

y_true = labels["relevant"].tolist()
print("method          threshold  precision  recall   f1")
for m, sc in methods.items():
    vals = [sc[n] for n in labels["resume"]]
    best = None
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = [1 if v >= t else 0 for v in vals]
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, t, precision_score(y_true, y_pred, zero_division=0),
                    recall_score(y_true, y_pred, zero_division=0))
    print(f"{m:<15} {best[1]:<10.2f} {best[2]:<10.2f} {best[3]:<8.2f} {best[0]:.2f}")
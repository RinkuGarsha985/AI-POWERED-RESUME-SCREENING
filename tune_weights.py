import pandas as pd
from sklearn.metrics import roc_auc_score
from src.parser import extract_text
from src.scoring import score_resume

labels = pd.read_csv("data/labels.csv")
jd = extract_text("samples/jd_python.txt")

sem, skill = {}, {}
for n in labels["resume"]:
    r = score_resume(extract_text("samples/" + n), jd)
    sem[n], skill[n] = r["semantic"], r["skill_overlap"]

y = labels["relevant"].tolist()
print("semantic weight   auc")
for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    vals = [w * sem[n] + (1 - w) * skill[n] for n in labels["resume"]]
    print(f"{w:<17} {roc_auc_score(y, vals):.3f}")
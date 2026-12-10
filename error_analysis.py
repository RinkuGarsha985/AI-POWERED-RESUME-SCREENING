import pandas as pd
from src.parser import extract_text
from src.scoring import score_resume

THRESH = 0.28  # replace with the 'final' threshold from evaluation_results.txt

labels = pd.read_csv("data/labels.csv")
jd = extract_text("samples/jd_python.txt")

for _, r in labels.iterrows():
    s = score_resume(extract_text("samples/" + r["resume"]), jd)
    pred = 1 if s["final"] >= THRESH else 0
    if pred != r["relevant"]:
        kind = "FALSE POSITIVE (ranked suitable, is not)" if pred == 1 else "FALSE NEGATIVE (missed a suitable one)"
        print(r["resume"], "->", kind, "| final:", s["final"], "| tfidf:", s["tfidf"])
        print("   missing skills:", ", ".join(s["missing"]))
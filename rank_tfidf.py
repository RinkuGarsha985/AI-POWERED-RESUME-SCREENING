import os
from src.parser import extract_text
from src.baseline import tfidf_score

jd = extract_text("samples/jd_python.txt")

rows = []
for f in os.listdir("samples"):
    if f.startswith("jd_") or not f.lower().endswith((".pdf", ".docx", ".txt")):
        continue
    text = extract_text("samples/" + f)
    if len(text) < 50:
        print("skipped (no text found):", f)
        continue
    rows.append((f, tfidf_score(text, jd)))

rows.sort(key=lambda r: r[1], reverse=True)
for i, (f, s) in enumerate(rows, 1):
    print(i, f, round(s, 3))
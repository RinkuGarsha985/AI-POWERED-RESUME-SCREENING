import os
from src.parser import extract_text
from src.baseline import tfidf_score
from src.matching import skill_overlap

jd = extract_text("samples/jd_python.txt")

rows = []
for f in os.listdir("samples"):
    if f.startswith("jd_") or not f.lower().endswith((".pdf", ".docx", ".txt")):
        continue
    text = extract_text("samples/" + f)
    if len(text) < 50:
        continue
    pct, matched, missing = skill_overlap(text, jd)
    rows.append((f, tfidf_score(text, jd), pct, matched, missing))

rows.sort(key=lambda r: r[2], reverse=True)

print("rank  resume          tfidf   skill%")
for i, (f, t, p, matched, missing) in enumerate(rows, 1):
    print(f"{i:<5} {f:<15} {t:<7.3f} {p*100:.0f}%")
    print("      missing:", ", ".join(missing) if missing else "none")
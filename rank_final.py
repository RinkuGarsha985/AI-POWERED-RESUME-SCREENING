import os
from src.parser import extract_text
from src.baseline import tfidf_score
from src.matching import skill_overlap
from src.semantic import semantic_score
from src.skills import anonymize

jd = extract_text("samples/jd_python.txt")

rows = []
for f in os.listdir("samples"):
    if f.startswith("jd_") or not f.lower().endswith((".pdf", ".docx", ".txt")):
        continue
    text = extract_text("samples/" + f)
    if len(text) < 50:
        continue
    pct, matched, missing = skill_overlap(text, jd)
    sem = max(semantic_score(anonymize(text), jd), 0)
    final = 0.6 * sem + 0.4 * pct
    rows.append((f, tfidf_score(text, jd), sem, pct, final, missing))

rows.sort(key=lambda r: r[4], reverse=True)
print("rank resume          tfidf  semantic skill%  FINAL")
for i, (f, t, s, p, fin, missing) in enumerate(rows, 1):
    print(f"{i:<4} {f:<15} {t:<6.3f} {s:<8.3f} {p*100:>4.0f}%   {fin:.3f}")
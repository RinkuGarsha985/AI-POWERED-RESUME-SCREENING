import os
import csv
import pandas as pd
from src.parser import extract_text
from src.skills import extract_skills

done = set()
if os.path.exists("data/labels.csv"):
    done = set(pd.read_csv("data/labels.csv")["resume"])

files = sorted(
    f for f in os.listdir("samples")
    if not f.startswith("jd_")
    and f.lower().endswith((".txt", ".pdf", ".docx"))
    and f not in done
)

is_new = not os.path.exists("data/labels.csv")
with open("data/labels.csv", "a", newline="") as fh:
    w = csv.writer(fh)
    if is_new:
        w.writerow(["resume", "relevant"])
    for f in files:
        text = extract_text("samples/" + f)
        print("\n====", f, "====")
        print(text[:700])
        print("SKILLS FOUND:", ", ".join(sorted(extract_skills(text))))
        a = input("Suitable for Python Developer job? 1=yes 0=no s=skip q=quit: ").strip().lower()
        if a == "q":
            break
        if a in ("0", "1"):
            w.writerow([f, a])
            fh.flush()
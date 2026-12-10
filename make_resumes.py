import pandas as pd

df = pd.read_csv("data/Resume.csv")
it = df[df["Category"] == "INFORMATION-TECHNOLOGY"].sample(20, random_state=1)
other = df[df["Category"] != "INFORMATION-TECHNOLOGY"].sample(15, random_state=1)
sel = pd.concat([it, other]).reset_index(drop=True)

rows = []
for i, r in sel.iterrows():
    name = f"cv{i + 1:02d}.txt"
    open("samples/" + name, "w", encoding="utf-8").write(str(r["Resume_str"]))
    rows.append((name, r["Category"]))

pd.DataFrame(rows, columns=["resume", "category"]).to_csv("data/cv_categories.csv", index=False)
print(len(rows), "files written")
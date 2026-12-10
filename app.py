import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
import torch
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from src.parser import extract_text
from src.scoring import rank_resumes

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
os.makedirs("uploads", exist_ok=True)
ALLOWED = (".pdf", ".docx", ".txt")
DEFAULT_THRESHOLD = 0.40

@app.route("/")
def index():
    return render_template("index.html", threshold=DEFAULT_THRESHOLD)

@app.route("/rank", methods=["POST"])
def rank():
    jd = request.form["jd"]
    try:
        threshold = float(request.form.get("threshold", DEFAULT_THRESHOLD))
    except ValueError:
        threshold = DEFAULT_THRESHOLD

    resumes = {}
    for f in request.files.getlist("resumes"):
        name = f.filename or ""
        if name.lower().endswith(ALLOWED) and not name.lower().startswith("jd_"):
            path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(name))
            f.save(path)
            text = extract_text(path)
            if len(text) >= 50:
                resumes[name] = text

    if not resumes or not jd.strip():
        return render_template("index.html", threshold=threshold,
                               error="Add a job description and at least one readable resume (PDF, DOCX or TXT).")

    results = rank_resumes(resumes, jd)
    for r in results:
        r["shortlisted"] = r["final"] >= threshold
    count = sum(1 for r in results if r["shortlisted"])
    return render_template("results.html", results=results, threshold=threshold, count=count)

if __name__ == "__main__":
    app.run(debug=False)
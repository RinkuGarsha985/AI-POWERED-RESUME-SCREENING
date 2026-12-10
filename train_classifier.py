import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

df = pd.read_csv("data/Resume.csv")

# keep out the 35 resumes you labelled (same sampling as make_resumes.py)
held = pd.concat([
    df[df["Category"] == "INFORMATION-TECHNOLOGY"].sample(20, random_state=1),
    df[df["Category"] != "INFORMATION-TECHNOLOGY"].sample(15, random_state=1),
]).index
df = df.drop(held).dropna(subset=["Resume_str"])

X_train, X_test, y_train, y_test = train_test_split(
    df["Resume_str"], df["Category"], test_size=0.2, random_state=42, stratify=df["Category"])

def make(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  max_features=30000, sublinear_tf=True, min_df=2)),
        ("clf", clf),
    ])

models = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

print("Training on", len(X_train), "resumes, testing on", len(X_test))
print(f"{'model':<20} {'accuracy':<10} macro-F1")
trained = {}
for name, clf in models.items():
    pipe = make(clf).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    trained[name] = pipe
    print(f"{name:<20} {accuracy_score(y_test, pred):<10.3f} {f1_score(y_test, pred, average='macro'):.3f}")

best = trained["Logistic Regression"]   # gives probabilities, used by the ranking
print("\nDetailed report for Logistic Regression:")
print(classification_report(y_test, best.predict(X_test), zero_division=0))

os.makedirs("models", exist_ok=True)
joblib.dump(best, "models/category_model.joblib")
print("Saved models/category_model.joblib")
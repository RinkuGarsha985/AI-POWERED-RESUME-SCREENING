from src.baseline import tfidf_score
from src.semantic import semantic_score

resume = "built REST APIs"
jd = "API development experience"

print("TF-IDF  :", round(tfidf_score(resume, jd), 3))
print("Semantic:", round(semantic_score(resume, jd), 3))
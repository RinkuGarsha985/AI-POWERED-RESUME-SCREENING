import sklearn, spacy, flask
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
print(model.encode("built REST APIs").shape)
from src.skills import extract_skills

text = open("samples/jd_python.txt").read()
print(extract_skills(text))
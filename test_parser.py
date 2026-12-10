import sys
from src.parser import extract_text

print(extract_text(sys.argv[1])[:500])
import os
import json
import re
import string

from pathlib import Path

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", 
    "and", "any", "are", "as", "at", "be", "because", "been", "before", 
    "being", "between", "both", "by", "for", "from", "further", "had", 
    "has", "have", "in", "into", "is", "it", "of", "on", "or", "that", 
    "the", "this", "to", "was", "with"
}

text = "Hello we are Aravind, Vaishnavi"
def extract_values(data):
    values = []

    if isinstance(data, dict):
        for key, value in data.items():
            values.extend(extract_values(value))
    
    elif isinstance(data, list):
        for item in data:
            values.extend(extract_values(item))

    else:
        values.append(data)

    return values

def extract_tokens_from_data(file_path: Path):
    documents = []

    for file in file_path.glob("*.json"):
        with open(file, "r", encoding="utf-8") as buffer:
            content = json.load(buffer)

        if isinstance(content, list):
            for item in content:
                tokens = extract_values(item)
                text = " ".join(str(word) for word in tokens if word is not None)

                cleaned_text = clean_text(text)
                documents.append(cleaned_text)

        elif isinstance(content, dict):
            tokens = extract_values(content)
            text = " ".join(str(word) for word in tokens if word is not None)

            cleaned_text = clean_text(text)
            documents.append(cleaned_text)

    return documents

def clean_text(text: str):
    text = text.lower()

    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    words = text.split()

    meaningful_words = [w for w in words if w not in STOP_WORDS and len(w) > 1]

    return " ".join(meaningful_words)  #string

if __name__ == "__main__":
    path = Path(__file__).parent.parent / "dataset"
    data = extract_tokens_from_data(path)

    print(data)

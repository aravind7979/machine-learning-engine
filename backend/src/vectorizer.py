from sklearn.feature_extraction.text import TfidfVectorizer

class DocumentVectorizer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def fit_transform(self, documents: list[str]):
        return self.vectorizer.fit_transform(documents)

    def transform(self, new_documents: list[str]):
        return self.vectorizer.transform(new_documents)

    def get_features(self):
        return self.vectorizer.get_feature_names_out()
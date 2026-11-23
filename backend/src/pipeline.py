import sys
import joblib
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessor import extract_tokens_from_data, clean_text
from src.vectorizer import DocumentVectorizer
from src.clusterer import DocumentClusterer

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def train_pipeline(n_clusters: int = 3):
    print("--- 1. Extracting & Preprocessing Documents ---")
    documents = extract_tokens_from_data(DATASET_DIR)
    print(f"Total processed documents: {len(documents)}")

    print("\n--- 2. Vectorizing (TF-IDF) ---")
    vectorizer = DocumentVectorizer()

    tfidf_matrix = vectorizer.fit_transform(documents)
    print(f"Matrix shape: {tfidf_matrix.shape} (Documents x Features)")

    print("\n--- 3. Training K-Means Clustering ---")
    clusterer = DocumentClusterer(n_clusters=n_clusters)
    labels = clusterer.train(tfidf_matrix)

    print("\n--- 4. Inspecting Cluster keywords ---")
    feature_names = vectorizer.get_features()
    cluster_keywords = clusterer.get_top_keywords(feature_names, top_n=4)

    for cluster_id, words in cluster_keywords.items():
        print(f"Cluster {cluster_id} represents: {', '.join(words)}")

    print("\n--- 5. Document Assignments ---")
    for idx, (doc, label) in enumerate(zip(documents, labels)):
        preview = doc[:60] + "..." if len(doc) > 60 else doc
        print(f"Doc {idx} [Cluster {label}]: {preview}")

    print("\n--- 5. Saving Models ---")
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib")
    joblib.dump(clusterer, MODELS_DIR / "clusterer.joblib")
    print(f"Successfully saved models to: {MODELS_DIR}")

def predict_cluster(new_text: str):
    vectorizer: DocumentVectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
    clusterer: DocumentClusterer = joblib.load(MODELS_DIR / "clusterer.joblib")

    cleaned = clean_text(new_text)

    vector = vectorizer.transform([cleaned])

    predicted_cluster = clusterer.model.predict(vector)[0]

    features = vectorizer.get_features()
    keywords = clusterer.get_top_keywords(features, top_n=3)[predicted_cluster]

    return {
        "text": new_text,
        "predicted_cluster": int(predicted_cluster),
        "cluster_topic_keywords": keywords
    }

if __name__ == "__main__":
    train_pipeline(n_clusters=3)

    print("\n================ TESTING INFERENCE ================")
    sample_text = "I want to train a convolutional neural network with gradient descent."
    result = predict_cluster(sample_text)
    
    print(f"New Text: '{result['text']}'")
    print(f"Assigned Cluster: {result['predicted_cluster']}")
    print(f"Cluster Theme: {result['cluster_topic_keywords']}")
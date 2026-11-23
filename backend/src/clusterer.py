import numpy as np
from sklearn.cluster import KMeans

class DocumentClusterer:
    def __init__(self, n_clusters: int = 2, random_state: int = 42):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state)

    def train(self, tfidf_matrix):
        self.model.fit(tfidf_matrix)
        return self.model.labels_

    def get_top_keywords(self, feature_names, top_n=3):
        centroids = self.model.cluster_centers_
        cluster_keywords = {}

        for cluster_id in range(self.n_clusters):
            top_word_indices = np.argsort(centroids[cluster_id])[::-1][:top_n]
            top_words = [feature_names[i] for i in top_word_indices]
            cluster_keywords[cluster_id] = top_words

        return cluster_keywords
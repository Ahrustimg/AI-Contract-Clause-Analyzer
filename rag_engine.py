import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ClauseRetriever:
    def __init__(self, json_path: str = "approved_clauses.json"):
        with open(json_path, "r", encoding="utf-8") as f:
            self.clauses = json.load(f)

        self.corpus = [
            f"{item['category']} {item['title']} {item['text']}"
            for item in self.clauses
        ]

        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    def retrieve(self, query_clause: str, top_k: int = 1) -> list[dict]:
        query_vec = self.vectorizer.transform([query_clause])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        ranked_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            clause_data = self.clauses[idx].copy()
            clause_data["similarity_score"] = round(float(similarities[idx]), 4)
            results.append(clause_data)

        return results
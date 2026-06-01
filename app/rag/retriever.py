"""
Runtime retriever: load FAISS index + movie profiles, provide search functions.
"""

import os
import csv
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # app/
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_PATH = os.path.join(DATA_DIR, "movie.index")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "movie_embeddings.npy")
PROFILES_PATH = os.path.join(DATA_DIR, "movie_profiles.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class MovieRetriever:
    _instance = None

    @classmethod
    def get_instance(cls):
        """Singleton — avoid reloading model/index on every tool call."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        print("[MovieRetriever] Loading embedding model...")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        print("[MovieRetriever] Loading FAISS index...")
        self.index = faiss.read_index(INDEX_PATH)
        with open(PROFILES_PATH, "r", encoding="utf-8") as f:
            self.profiles = json.load(f)
        # Load pre-computed embeddings for similar-movie lookup
        self.embeddings = np.load(EMBEDDINGS_PATH)
        # Build title lookup (lowercase → index)
        self.title_map = {}
        for i, p in enumerate(self.profiles):
            key = p["title"].lower().strip()
            self.title_map[key] = i
        print(f"[MovieRetriever] Ready — {len(self.profiles)} movies loaded")

    def search(self, query: str, top_k: int = 10):
        """Semantic search: return top-k movies most relevant to the query."""
        vec = self.model.encode([query], normalize_embeddings=True)
        vec = np.array(vec, dtype="float32")
        scores, indices = self.index.search(vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            p = self.profiles[idx]
            results.append({
                "title": p["title"],
                "year": p["year"],
                "avg_rating": p["avg_rating"],
                "review_count": p["review_count"],
                "similarity_score": round(float(score), 4),
            })
        return results

    def find_by_title(self, title: str):
        """Exact title lookup (case-insensitive). Returns profile or None."""
        key = title.lower().strip()
        if key in self.title_map:
            return self.profiles[self.title_map[key]]
        # Fuzzy: try partial match
        for k, idx in self.title_map.items():
            if key in k or k in key:
                return self.profiles[idx]
        return None

    def get_reviews(self, title: str, max_reviews: int = 8):
        """Load actual reviews from CSV for a given movie title."""
        profile = self.find_by_title(title)
        if not profile:
            return None
        csv_path = profile["csv_path"]
        if not os.path.exists(csv_path):
            return None
        reviews = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rating = row.get("rating", "").strip()
                text = row.get("review_text", "").strip()
                if text:
                    reviews.append({"rating": rating, "text": text})
        # Sort by rating (highest first), take top N
        reviews.sort(key=lambda r: float(r["rating"]) if r["rating"] else 0, reverse=True)
        return {
            "title": profile["title"],
            "year": profile["year"],
            "avg_rating": profile["avg_rating"],
            "review_count": profile["review_count"],
            "reviews": reviews[:max_reviews],
        }

    def get_similar_movies(self, title: str, top_k: int = 10):
        """Find movies similar to a given movie using its pre-computed embedding."""
        profile = self.find_by_title(title)
        if not profile:
            return self.search(f"movies similar to {title}", top_k)
        idx = self.title_map.get(profile["title"].lower().strip())
        if idx is None:
            return self.search(f"movies similar to {title}", top_k)
        # Use the movie's actual embedding vector for similarity search
        query_vec = self.embeddings[idx:idx+1].copy()
        scores, indices = self.index.search(query_vec, top_k + 1)
        results = []
        for score, i in zip(scores[0], indices[0]):
            if i < 0 or i == idx:
                continue
            p = self.profiles[i]
            results.append({
                "title": p["title"],
                "year": p["year"],
                "avg_rating": p["avg_rating"],
                "review_count": p["review_count"],
                "similarity_score": round(float(score), 4),
            })
        return results[:top_k]

    def hybrid_search(self, query: str, base_top_k: int = 30, expansion_top_k: int = 20, final_top_k: int = 50):
        """Hybrid search combining semantic and keyword-based retrieval."""
        # Step 1: Semantic search
        semantic_results = self.search(query, top_k=base_top_k)
        semantic_titles = set(r['title'].lower() for r in semantic_results)

        # Step 2: Keyword-based expansion
        keyword_results = []
        for title in semantic_titles:
            similar_movies = self.get_similar_movies(title, top_k=expansion_top_k)
            for movie in similar_movies:
                if movie['title'].lower() not in semantic_titles:
                    keyword_results.append(movie)

        # Combine and deduplicate results
        combined_results = semantic_results + keyword_results
        combined_results = {r['title'].lower(): r for r in combined_results}.values()

        # Step 3: Sort by similarity score and truncate to final_top_k
        sorted_results = sorted(combined_results, key=lambda r: r['similarity_score'], reverse=True)
        return sorted_results[:final_top_k]

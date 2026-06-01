"""
Pre-processing script: build movie profiles and FAISS index from review CSVs.
Run this once (or when data changes):
    cd movie_recommendation
    python3 -m src.rag.build_index
"""

import os
import csv
import json
import random
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------- paths ----------
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # app/
BASE_DIR = os.path.dirname(APP_DIR)  # movie_recommendation/
REVIEW_DIR = os.path.join(BASE_DIR, "review整合")
OUTPUT_DIR = os.path.join(APP_DIR, "data")
INDEX_PATH = os.path.join(OUTPUT_DIR, "movie.index")
EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "movie_embeddings.npy")
PROFILES_PATH = os.path.join(OUTPUT_DIR, "movie_profiles.json")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_SAMPLE_REVIEWS = 10        # sample reviews per movie for profile text
MAX_REVIEW_CHARS = 500         # truncate each sampled review
SEED = 42


def parse_csv(filepath):
    """Read a letterboxd review CSV, return list of (rating, review_text)."""
    rows = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rating = row.get("rating", "")
            text = row.get("review_text", "")
            rows.append((rating.strip(), text.strip()))
    return rows


def build_profile_text(title, year, avg_rating, review_count, sample_reviews):
    """Compose a text representation of a movie for embedding."""
    parts = [f"Movie: {title} ({year})"]
    parts.append(f"Average rating: {avg_rating:.2f}/5 based on {review_count} reviews.")
    if sample_reviews:
        parts.append("Selected user reviews:")
        for r in sample_reviews:
            parts.append(f"- {r}")
    return "\n".join(parts)


def collect_movies():
    """Scan review整合/ folder structure and collect all movie CSVs."""
    movies = []
    for folder in sorted(os.listdir(REVIEW_DIR)):
        folder_path = os.path.join(REVIEW_DIR, folder)
        if not os.path.isdir(folder_path) or folder.startswith("."):
            continue
        for fname in os.listdir(folder_path):
            if not fname.endswith(".csv"):
                continue
            name = fname.replace("_letterboxd_reviews.csv", "")
            parts = name.rsplit("_", 1)
            if len(parts) == 2:
                title = parts[0].replace("_", " ")
                year = parts[1]
            else:
                title = name.replace("_", " ")
                year = "unknown"
            csv_path = os.path.join(folder_path, fname)
            movies.append({
                "title": title,
                "year": year,
                "csv_path": csv_path,
                "filename": fname,
            })
    return movies


def build_profiles(movies):
    """Build a text profile for each movie from its reviews."""
    random.seed(SEED)
    profiles = []
    for i, m in enumerate(movies):
        rows = parse_csv(m["csv_path"])
        ratings = [float(r) for r, _ in rows if r]
        avg_rating = sum(ratings) / len(ratings) if ratings else 0.0
        review_count = len(rows)

        # Sample reviews for profile text (prefer ones with text)
        reviews_with_text = [(r, t) for r, t in rows if t]
        if len(reviews_with_text) > MAX_SAMPLE_REVIEWS:
            sampled = random.sample(reviews_with_text, MAX_SAMPLE_REVIEWS)
        else:
            sampled = reviews_with_text

        sample_texts = []
        for rating, text in sampled:
            snippet = text[:MAX_REVIEW_CHARS]
            if rating:
                snippet = f"[{rating}/5] {snippet}"
            sample_texts.append(snippet)

        profile_text = build_profile_text(
            m["title"], m["year"], avg_rating, review_count, sample_texts
        )

        profiles.append({
            "title": m["title"],
            "year": m["year"],
            "avg_rating": round(avg_rating, 2),
            "review_count": review_count,
            "rated_count": len(ratings),
            "csv_path": m["csv_path"],
            "filename": m["filename"],
            "profile_text": profile_text,
        })

        if (i + 1) % 200 == 0 or (i + 1) == len(movies):
            print(f"  Processed {i + 1}/{len(movies)} movies")

    return profiles


def build_faiss_index(profiles, model):
    """Encode profile texts and build a FAISS index."""
    texts = [p["profile_text"] for p in profiles]
    print(f"Encoding {len(texts)} movie profiles...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = np.array(embeddings, dtype="float32")

    # Normalize for cosine similarity (use inner product index)
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine after normalization
    index.add(embeddings)

    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index, embeddings


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=== Step 1: Collecting movies ===")
    movies = collect_movies()
    print(f"Found {len(movies)} movies")

    print("\n=== Step 2: Building profiles ===")
    profiles = build_profiles(movies)

    print("\n=== Step 3: Loading embedding model ===")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("\n=== Step 4: Building FAISS index ===")
    index, embeddings = build_faiss_index(profiles, model)

    print("\n=== Step 5: Saving ===")
    # Save FAISS index
    faiss.write_index(index, INDEX_PATH)
    print(f"  Index saved to {INDEX_PATH}")

    # Save raw embeddings for similar-movie lookup
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"  Embeddings saved to {EMBEDDINGS_PATH}")

    # Save profiles (without profile_text to save space, it can be rebuilt)
    profiles_slim = []
    for p in profiles:
        profiles_slim.append({
            "title": p["title"],
            "year": p["year"],
            "avg_rating": p["avg_rating"],
            "review_count": p["review_count"],
            "rated_count": p["rated_count"],
            "csv_path": p["csv_path"],
            "filename": p["filename"],
        })
    with open(PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump(profiles_slim, f, ensure_ascii=False, indent=2)
    print(f"  Profiles saved to {PROFILES_PATH}")

    print("\n=== Done! ===")
    print(f"  {len(profiles)} movies indexed")
    print(f"  Index: {INDEX_PATH}")
    print(f"  Profiles: {PROFILES_PATH}")


if __name__ == "__main__":
    main()

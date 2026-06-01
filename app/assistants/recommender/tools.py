"""
Movie data retrieval tool functions.
Uses RAG (FAISS + sentence-transformers) to search through 2,703 movies
with 269K Letterboxd user reviews.
"""

import json
import streamlit as st
from app.rag.retriever import MovieRetriever


def _get_retriever():
    return MovieRetriever.get_instance()


def _get_threshold():
    return st.session_state.get("similarity_threshold", 0.3)


TOP_K = 10


def search_by_genre(genre: str, mood: str = None):
    """
    Search for movies by genre and optional mood using semantic search
    over Letterboxd review profiles.
    """
    query_parts = [genre]
    if mood:
        query_parts.append(mood)
    query = " ".join(query_parts) + " movies"

    retriever = _get_retriever()
    results = retriever.search(query, top_k=TOP_K)
    results = [r for r in results if r["similarity_score"] >= _get_threshold()]

    if not results:
        return f"No movies found for genre='{genre}', mood='{mood}'. Try lowering the similarity threshold."

    lines = [f"Found {len(results)} movies matching genre='{genre}'" +
             (f", mood='{mood}'" if mood else "") + ":\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i}. {r['title']} ({r['year']}) — "
            f"avg rating: {r['avg_rating']}/5, "
            f"{r['review_count']} reviews, "
            f"relevance: {r['similarity_score']}"
        )
    return "\n".join(lines)


def search_similar_movies(movie_title: str):
    """
    Find movies similar to a given movie based on review profile similarity.
    """
    retriever = _get_retriever()
    results = retriever.get_similar_movies(movie_title, top_k=TOP_K)
    results = [r for r in results if r["similarity_score"] >= _get_threshold()]

    if not results:
        return f"Could not find similar movies for '{movie_title}'. Try lowering the similarity threshold."

    lines = [f"Movies similar to '{movie_title}':\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i}. {r['title']} ({r['year']}) — "
            f"avg rating: {r['avg_rating']}/5, "
            f"{r['review_count']} reviews, "
            f"similarity: {r['similarity_score']}"
        )
    return "\n".join(lines)


def get_movie_details(movie_title: str):
    """
    Get detailed information about a specific movie from our review database.
    """
    retriever = _get_retriever()
    profile = retriever.find_by_title(movie_title)

    if not profile:
        return f"Movie '{movie_title}' not found in our database."

    # Also grab a few reviews for context
    review_data = retriever.get_reviews(movie_title, max_reviews=5)
    lines = [
        f"Title: {profile['title']}",
        f"Year: {profile['year']}",
        f"Average Rating: {profile['avg_rating']}/5",
        f"Total Reviews: {profile['review_count']}",
        f"Reviews with Rating: {profile['rated_count']}",
    ]
    if review_data and review_data["reviews"]:
        lines.append("\nSelected User Reviews:")
        for j, rev in enumerate(review_data["reviews"], 1):
            rating_str = f"[{rev['rating']}/5] " if rev["rating"] else ""
            text = rev["text"][:300]
            lines.append(f"  {j}. {rating_str}{text}")
    return "\n".join(lines)


def search_reviews(movie_title: str):
    """
    Search for Letterboxd user reviews of a specific movie.
    """
    retriever = _get_retriever()
    review_data = retriever.get_reviews(movie_title, max_reviews=8)

    if not review_data:
        return f"No reviews found for '{movie_title}'."

    lines = [
        f"Reviews for '{review_data['title']}' ({review_data['year']}):",
        f"Average Rating: {review_data['avg_rating']}/5 ({review_data['review_count']} total reviews)\n",
    ]
    for j, rev in enumerate(review_data["reviews"], 1):
        rating_str = f"[{rev['rating']}/5] " if rev["rating"] else "[no rating] "
        text = rev["text"][:400]
        lines.append(f"{j}. {rating_str}{text}")
    return "\n".join(lines)

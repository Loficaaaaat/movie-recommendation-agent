# -*- coding: utf-8 -*-
"""
RAG + LLM 完整 Pipeline 评测
-----------------------------
流程: 用户请求 → RAG检索候选电影 → LLM理解意图+从候选中推荐10部 → 评测
对比: 纯RAG检索 vs RAG+LLM完整pipeline

用法:
    cd movie_recommendation
    python3 -m src.evaluation.eval_rag_llm
"""

import os, json, math, csv, re, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from datetime import datetime
from rapidfuzz import process as fuzz_process, fuzz
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── config ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_JSON = os.path.join(BASE_DIR, "推荐prompt", "OCG_movie_296.json")
CANDIDATE_CSV = os.path.join(BASE_DIR, "推荐prompt", "movie_titles.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation_results")

API_KEY = os.environ.get("API_KEY")
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("MODEL", "deepseek-chat")

FUZZY_THRESHOLD = 85
TOP_K = 10
RAG_CANDIDATES = 30  # retrieve more candidates for LLM to pick from
SAVE_EVERY = 10
RATE_LIMIT_DELAY = 0.5

# ── LLM prompt (CoT strategy with RAG candidates) ──
SYSTEM_PROMPT = """You are a professional recommendation agent purpose-built for Narrative-Driven Movie Recommendation.

[ROLE]
- Deep parsing of narrative intent in free-form user requests (emotional tone, genre, protagonist archetype, plot structure)
- Mapping subjective narrative needs to matchable objective movie features
- Improving recommendation accuracy through explicit reasoning chains

[MANDATORY OUTPUT RULES — violations cause evaluation failure]
1. Output only valid JSON at the end, nothing else
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)".
   Correct: "Persona (1966)", "The Dark Knight (2008)", "Mulholland Dr. (2001)"
   Wrong: "Mulholland Drive", "dark knight (2008)", any non-English title. Use standard IMDB naming formats.
4. year (integer) must exactly match the year in parentheses in title
5. You may recommend movies from the candidate list OR from your own knowledge, but only films with confirmed IMDB records
6. Do not recommend TV series, miniseries, web shorts, or documentary series
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020."""

USER_TEMPLATE = """[Complete Reasoning Example]

User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Step 1 | Narrative Decomposition
• Emotional tone: disorientation, psychological pressure, uncanny aesthetics
• Genre signals: psychological thriller, surrealism, art-house cinema (implicit)
• Protagonist archetype: young woman at the edge of identity crisis or reality collapse
• Narrative structure: identity dissolution arc, blurred line between reality and hallucination
• Anti-preferences: mainstream commercial cinema, straightforward linear narrative

Step 2 | Deep Intent
The user needs female identity-dissolution narratives wrapped in surrealist aesthetics.

Step 3 | Candidate Reasoning (internal check)
Strong match: Persona, Inland Empire, Repulsion, 3 Women, Perfect Blue — all confirmed IMDB ✓
Medium match: Antichrist, Le locataire, Suspiria, The Neon Demon, Altered States — all confirmed IMDB ✓
Format check: all titles follow "Original English Title (year)" ✓

Output:
{{
  "recommendations": [
    {{"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure — the foundational text of identity-dissolution cinema."}},
    {{"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative where reality and fiction dissolve."}},
    {{"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear — oppressive and relentlessly uncanny."}},
    {{"rank": 4, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman in extreme psychological extremity — dark, highly stylized, uncompromising."}},
    {{"rank": 5, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid identity-loss as an ordinary man slides into collapse within everyday space."}},
    {{"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative — elusive, ethereal, quietly disturbing."}},
    {{"rank": 7, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity shatters alongside reality — psychological thriller in animated form."}},
    {{"rank": 8, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution — the surrealist horror visual landmark."}},
    {{"rank": 9, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion — alienation rendered in hyper-stylized form."}},
    {{"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction — surreal sci-fi meets psychological horror."}}
  ]
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
[New Request]

User request: \"\"\"{query}\"\"\"

Here are candidate movies retrieved from our review database, ranked by relevance:
{candidates}

Follow these steps, then output ONLY the final JSON:

Step 1 | Narrative Decomposition
Extract: emotional tone / genre signals / protagonist archetype / narrative structure / anti-preferences

Step 2 | Deep Intent
One sentence summarizing the user's core emotional need.

Step 3 | Candidate Reasoning (internal, not output)
• Consider 12–15 candidates from the list above AND your own knowledge, mark strong/medium match
• Pool check: confirmed IMDB records only — replace uncertain ones
• Format pre-check: all titles in "Original English Title (year)" format
• Remove anti-preference conflicts; keep Top 10

Output ONLY the following JSON, nothing else:
{{
  "recommendations": [
    {{
      "rank": 1,
      "title": "Original English Title (year)",
      "year": YYYY,
      "reason": "one sentence tied to the user's deep intent"
    }}
  ]
}}"""


# ── metrics ──
def precision_at_k(predicted, ground_truth, k):
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / k if k > 0 else 0.0

def recall_at_k(predicted, ground_truth, k):
    if not ground_truth:
        return 0.0
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / len(ground_truth)

def ndcg_at_k(predicted, ground_truth, k):
    dcg = sum(
        (1 / math.log2(i + 2)) for i, t in enumerate(predicted[:k]) if t in ground_truth
    )
    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# ── candidate pool ──
def load_candidate_pool(csv_path):
    pool_dict, pool_list = {}, []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            title = row.get('movie_title', '').strip()
            if title:
                pool_dict[title.lower()] = title
                pool_list.append(title)
    return pool_dict, pool_list


def align_title(predicted, pool_dict, pool_list, threshold=FUZZY_THRESHOLD):
    pred_lower = predicted.lower().strip()
    if pred_lower in pool_dict:
        return pool_dict[pred_lower]
    result = fuzz_process.extractOne(predicted, pool_list, scorer=fuzz.token_sort_ratio)
    if result and result[1] >= threshold:
        return result[0]
    return None


def align_gt_title(gt_title, pool_dict, pool_list):
    aligned = align_title(gt_title, pool_dict, pool_list, threshold=70)
    return aligned if aligned else gt_title


# ── LLM call ──
def call_llm(client, query, candidates_text):
    user_content = USER_TEMPLATE.format(query=query, candidates=candidates_text)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            timeout=180,
        )
        # Handle thinking model: content might be in reasoning_content vs content
        msg = resp.choices[0].message
        content = getattr(msg, 'content', None) or ''
        return content.strip()
    except Exception as e:
        print(f"  LLM error: {e}")
        return None


def parse_recommendations(raw_output):
    if not raw_output:
        return []
    # Strip markdown code blocks
    raw = re.sub(r'```(?:json)?\s*', '', raw_output).strip().rstrip('`').strip()
    start = raw.find('{')
    if start == -1:
        return []
    depth, end = 0, -1
    for i, ch in enumerate(raw[start:], start):
        if ch == '{': depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return []
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return []
    recs = obj.get("recommendations", [])
    titles = []
    for item in recs:
        if isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            if title:
                titles.append(title)
    return titles[:10]


def format_candidates(rag_results):
    lines = []
    for i, r in enumerate(rag_results, 1):
        lines.append(
            f"{i}. {r['title']} ({r['year']}) — "
            f"avg rating: {r['avg_rating']}/5, "
            f"{r['review_count']} reviews, "
            f"relevance: {r['similarity_score']}"
        )
    return "\n".join(lines)


def process_one_sample(args):
    """Process a single sample (thread worker function)."""
    idx, sample, retriever, client, pool_dict, pool_list = args
    query = sample["narrative query"]
    ground_truth_raw = sample.get("merged_result", [])

    if not ground_truth_raw:
        return None

    # Align ground truth
    gt_aligned = set()
    for gt in ground_truth_raw:
        aligned = align_gt_title(gt, pool_dict, pool_list)
        gt_aligned.add(aligned.lower())

    # Step 1: RAG retrieval
    rag_results = retriever.search(query, top_k=RAG_CANDIDATES)
    candidates_text = format_candidates(rag_results)

    # Step 2: LLM recommendation
    raw_output = call_llm(client, query, candidates_text)

    if not raw_output:
        return {
            "sample_idx": idx, "query": query[:150],
            "precision@10": 0, "recall@10": 0, "ndcg@10": 0,
            "parse_status": "failed", "recommendations": [],
        }

    # Step 3: Parse LLM output
    rec_titles = parse_recommendations(raw_output)

    # Step 4: Align to candidate pool
    predicted_aligned = []
    rec_details = []
    for title in rec_titles:
        aligned = align_title(title, pool_dict, pool_list)
        aligned_lower = (aligned or title).lower()
        predicted_aligned.append(aligned_lower)
        rec_details.append({
            "llm_title": title,
            "aligned_title": aligned or title,
            "is_hit": aligned_lower in gt_aligned,
        })

    # Step 5: Compute metrics
    p10 = precision_at_k(predicted_aligned, gt_aligned, 10)
    r10 = recall_at_k(predicted_aligned, gt_aligned, 10)
    n10 = ndcg_at_k(predicted_aligned, gt_aligned, 10)

    return {
        "sample_idx": idx,
        "query": query[:150],
        "n_gt": len(gt_aligned),
        "n_recommended": len(predicted_aligned),
        "precision@10": round(p10, 4),
        "recall@10": round(r10, 4),
        "ndcg@10": round(n10, 4),
        "parse_status": "ok" if len(rec_titles) == 10 else "partial",
        "recommendations": rec_details,
        "ground_truth": ground_truth_raw,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel workers")
    args = parser.parse_args()
    NUM_WORKERS = args.workers

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading test data...")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"  {len(test_data)} test cases")

    print("Loading candidate pool...")
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(pool_list)} candidate movies")

    print("Loading RAG retriever...")
    from src.rag.retriever import MovieRetriever
    retriever = MovieRetriever.get_instance()

    print("Initializing LLM client...")
    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

    # Check for checkpoint
    checkpoint_path = os.path.join(OUTPUT_DIR, "rag_llm_checkpoint.json")
    results = []
    done_indices = set()
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        done_indices = {r["sample_idx"] for r in results}
        print(f"  Resuming from checkpoint: {len(results)} samples done")

    # Build task list (skip already-done samples)
    tasks = []
    for idx, sample in enumerate(test_data):
        if idx in done_indices:
            continue
        tasks.append((idx, sample, retriever, client, pool_dict, pool_list))

    print(f"\nRunning RAG+LLM evaluation with {NUM_WORKERS} workers...")
    print(f"  Remaining: {len(tasks)} samples\n")

    completed = 0
    total_tasks = len(tasks)

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        future_to_idx = {executor.submit(process_one_sample, t): t[0] for t in tasks}

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"  [idx={idx}] Exception: {e}")
                result = None

            if result is not None:
                results.append(result)

            completed += 1
            if completed % 10 == 0:
                # Sort by sample_idx for consistent metrics
                results_sorted = sorted(results, key=lambda x: x["sample_idx"])
                all_p = [r["precision@10"] for r in results_sorted]
                all_r = [r["recall@10"] for r in results_sorted]
                all_n = [r["ndcg@10"] for r in results_sorted]
                print(f"  [{len(results)}/{len(test_data)}] "
                      f"P@10={np.mean(all_p):.4f} R@10={np.mean(all_r):.4f} NDCG@10={np.mean(all_n):.4f}")
                # Save checkpoint
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(results_sorted, f, ensure_ascii=False, indent=2)

    # Final: sort results by index
    results = sorted(results, key=lambda x: x["sample_idx"])
    all_p10 = [r["precision@10"] for r in results]
    all_r10 = [r["recall@10"] for r in results]
    all_n10 = [r["ndcg@10"] for r in results]

    # Final summary
    print(f"\n{'='*50}")
    print(f"RAG+LLM Evaluation Results ({len(results)} samples)")
    print(f"{'='*50}")
    avg_p10 = np.mean(all_p10)
    avg_r10 = np.mean(all_r10)
    avg_n10 = np.mean(all_n10)
    print(f"  Precision@10 = {avg_p10:.4f}")
    print(f"  Recall@10    = {avg_r10:.4f}")
    print(f"  NDCG@10      = {avg_n10:.4f}")

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = os.path.join(OUTPUT_DIR, f"rag_llm_eval_detail_{timestamp}.json")
    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    summary = {
        "method": "RAG + LLM (DeepSeek)",
        "rag_model": "all-MiniLM-L6-v2",
        "llm_model": MODEL,
        "rag_candidates": RAG_CANDIDATES,
        "n_samples": len(results),
        "top_k": TOP_K,
        "avg_precision@10": round(avg_p10, 4),
        "avg_recall@10": round(avg_r10, 4),
        "avg_ndcg@10": round(avg_n10, 4),
        "per_sample_precision@10": [round(x, 4) for x in all_p10],
        "per_sample_recall@10": [round(x, 4) for x in all_r10],
        "per_sample_ndcg@10": [round(x, 4) for x in all_n10],
    }
    summary_path = os.path.join(OUTPUT_DIR, f"rag_llm_eval_summary_{timestamp}.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n  Detail → {detail_path}")
    print(f"  Summary → {summary_path}")

    # Cleanup checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    return summary


if __name__ == "__main__":
    main()

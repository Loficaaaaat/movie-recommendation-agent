# -*- coding: utf-8 -*-
"""
RAG + LLM Agent 评测（支持多模型 × 多策略 × 并行）
用法:
    cd movie_recommendation
    python3 -m src.evaluation.run_agent_eval --model gpt-5.4 --strategy cot --backend apiapi --workers 5
    python3 -m src.evaluation.run_agent_eval --model deepseek-chat --strategy zero_shot --backend deepseek --workers 5
"""

import os, re, json, csv, math, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from rapidfuzz import process as fuzz_process, fuzz
from openai import OpenAI

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_JSON = os.path.join(BASE_DIR, "推荐prompt", "OCG_movie_296.json")
CANDIDATE_CSV = os.path.join(BASE_DIR, "推荐prompt", "movie_titles.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "rag_agent")

# ── Backends ──
BACKENDS = {
    "apiapi": {
        "base_url": "https://apiapi.chat/v1",
        "api_key": "sk-3Eujrbm24yuG4GG1KXdi3qJ5EzmATNPZxZzzMlsgd8HfEFup",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key": "sk-f172068f336c4f7f82e9ac2778af0b8f",
    },
}

FUZZY_THRESHOLD = 85
EVAL_K = [1, 5, 10]
RAG_CANDIDATES = 30
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3


# ══════════════════════════════════════════════
# Prompt Templates (3 strategies, with RAG candidates)
# ══════════════════════════════════════════════
SYSTEM_ZERO_SHOT = """You are a world-class movie recommendation expert with encyclopedic knowledge of cinema. Your goal is to recommend the 10 most relevant movies for a user's request.

[YOUR APPROACH]
1. PRIMARILY rely on your own deep cinema knowledge to identify the best matches
2. Use the provided reference list ONLY as supplementary context — it may contain good suggestions, but many great matches will NOT be on that list
3. Think broadly: consider obscure classics, international cinema, cult films, and hidden gems that match the user's taste profile

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text whatsoever
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
   Correct: "Mulholland Dr. (2001)", "The Dark Knight (2008)"
   Wrong: any non-English title, missing year, or wrong format.
4. year (integer) must exactly match the year in parentheses in title
5. Prioritize YOUR OWN knowledge — the reference list is just a starting point
6. Do not recommend TV series, web shorts, or any film you are uncertain actually exists
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

USER_ZERO_SHOT = """User's movie recommendation request:
\"\"\"{query}\"\"\"

For reference, here are some potentially relevant movies from a database (but do NOT limit yourself to this list):
{candidates}

Using your expert cinema knowledge (the reference list is just supplementary context), recommend exactly 10 movies that best match this user's taste. Output strictly in the specified JSON format."""


SYSTEM_FEW_SHOT = """You are a movie recommendation system with access to a review database. Given a user's narrative request and retrieved candidate movies, recommend 10 movies that best match it.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text
2. Recommend exactly 10 movies
3. title must strictly follow: "Original English Title (release year)"
4. year integer must exactly match the year in parentheses in title
5. You may recommend from the candidate list OR your own knowledge
6. Only recommend films with confirmed IMDB records
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

USER_FEW_SHOT = """[Example 1]
User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."
Retrieved candidates: Persona (1966), Repulsion (1965), The Neon Demon (2016), 3 Women (1977), Suspiria (1977), ...

Output:
{{
  "recommendations": [
    {{"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure."}},
    {{"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative."}},
    {{"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear."}},
    {{"rank": 4, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman descends into extreme psychological extremity."}},
    {{"rank": 5, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid descent into madness."}},
    {{"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative."}},
    {{"rank": 7, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution."}},
    {{"rank": 8, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion."}},
    {{"rank": 9, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity disintegrates."}},
    {{"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction."}}
  ]
}}

[New Request]
User request: \"\"\"{query}\"\"\"

Here are candidate movies retrieved from our review database, ranked by relevance:
{candidates}

Recommend 10 movies based on the user's request and these candidates. Output strictly in the specified format."""


SYSTEM_COT = """You are a world-class cinephile recommendation agent with encyclopedic film knowledge, enhanced with a reference database for context.

[ROLE]
- Deep parsing of narrative intent in free-form user requests (emotional tone, genre, protagonist archetype, plot structure)
- Using your vast cinema knowledge as the PRIMARY recommendation source
- The reference list provides context clues about the user's taste direction, but should NOT constrain your recommendations
- Improving recommendation accuracy through explicit reasoning chains

[MANDATORY OUTPUT RULES — violations cause evaluation failure]
1. Output only valid JSON at the end, nothing else
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)".
   Correct: "Persona (1966)", "The Dark Knight (2008)", "Mulholland Dr. (2001)"
   Wrong: "Mulholland Drive", "dark knight (2008)", any non-English title.
4. year (integer) must exactly match the year in parentheses in title
5. PRIMARILY use your own knowledge — reference list is supplementary context only
6. Do not recommend TV series, miniseries, web shorts, or documentary series
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020."""

USER_COT = """[Complete Reasoning Example]

User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."
Retrieved candidates: Persona (1966), Repulsion (1965), The Neon Demon (2016), 3 Women (1977), Suspiria (1977), ...

Step 1 | Narrative Decomposition
- Emotional tone: disorientation, psychological pressure, uncanny aesthetics
- Genre signals: psychological thriller, surrealism, art-house cinema
- Protagonist archetype: young woman at the edge of identity crisis
- Narrative structure: identity dissolution arc
- Anti-preferences: mainstream commercial cinema, linear narrative

Step 2 | Deep Intent
The user needs female identity-dissolution narratives wrapped in surrealist aesthetics.

Step 3 | Candidate Reasoning
From retrieved candidates: Persona ✓, Repulsion ✓, 3 Women ✓, Suspiria ✓, The Neon Demon ✓
From own knowledge: Inland Empire ✓, Antichrist ✓, Perfect Blue ✓, Le locataire ✓, Altered States ✓

Output:
{{
  "recommendations": [
    {{"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure."}},
    {{"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative."}},
    {{"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear."}},
    {{"rank": 4, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman in extreme psychological extremity."}},
    {{"rank": 5, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid identity-loss within everyday space."}},
    {{"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative."}},
    {{"rank": 7, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity shatters alongside reality."}},
    {{"rank": 8, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution."}},
    {{"rank": 9, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion."}},
    {{"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction."}}
  ]
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
[New Request]

User request: \"\"\"{query}\"\"\"

For reference, here are some potentially relevant movies from a database (do NOT limit yourself to this list):
{candidates}

Follow these steps, then output ONLY the final JSON:

Step 1 | Narrative Decomposition
Extract: emotional tone / genre signals / protagonist archetype / narrative structure / anti-preferences

Step 2 | Deep Intent
One sentence summarizing the user's core emotional need.

Step 3 | Expert Recommendation
- PRIMARILY draw from your own encyclopedic cinema knowledge
- The reference list above provides taste direction clues, but most of your best picks should come from YOUR expertise
- Consider obscure classics, international cinema, cult films beyond the reference list
- Mark strong/medium match, confirmed IMDB records only
- Remove anti-preference conflicts; keep Top 10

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

PROMPTS = {
    "zero_shot": (SYSTEM_ZERO_SHOT, USER_ZERO_SHOT),
    "few_shot":  (SYSTEM_FEW_SHOT,  USER_FEW_SHOT),
    "cot":       (SYSTEM_COT,       USER_COT),
}


# ══════════════════════════════════════════════
# Core Functions
# ══════════════════════════════════════════════
def call_llm(client, model, system_prompt, user_content):
    """Returns (content, token_usage_dict) or (None, None)."""
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "timeout": REQUEST_TIMEOUT,
            }
            if "deepseek" in model.lower() or "qwen" in model.lower():
                kwargs["extra_body"] = {"enable_thinking": False}
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = getattr(msg, 'content', None) or ''
            usage = None
            if resp.usage:
                usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
            return content.strip(), usage
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(5 * (attempt + 1))
            else:
                return None, None
    return None, None


def extract_json_block(raw: str) -> Optional[str]:
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
    raw = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()
    start = raw.find('{')
    if start == -1:
        return None
    depth, end = 0, -1
    for i, ch in enumerate(raw[start:], start):
        if ch == '{': depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    return raw[start:end + 1] if end != -1 else None


def parse_recommendations(raw_output: str):
    if not raw_output:
        return [], "failed"
    json_str = extract_json_block(raw_output)
    if not json_str:
        return [], "failed"
    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        json_str = json_str.replace('None', 'null').replace('True', 'true').replace('False', 'false')
        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError:
            return [], "failed"
    recs = obj.get("recommendations", [])
    if not isinstance(recs, list):
        return [], "failed"
    cleaned = []
    for item in recs:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        year = item.get("year")
        rank = item.get("rank", len(cleaned) + 1)
        reason = str(item.get("reason", "")).strip()
        if not re.search(r'\(\d{4}\)', title):
            if year and re.match(r'^\d{4}$', str(year)):
                title = f"{title} ({year})"
            else:
                continue
        if not year:
            m = re.search(r'\((\d{4})\)', title)
            if m:
                year = int(m.group(1))
        cleaned.append({"rank": int(rank), "title": title, "year": int(year) if year else None, "reason": reason})
    status = "ok" if len(cleaned) == 10 else ("partial" if cleaned else "failed")
    return cleaned, status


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


def precision_at_k(predicted, ground_truth, k):
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / k if k > 0 else 0.0

def recall_at_k(predicted, ground_truth, k):
    if not ground_truth:
        return 0.0
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / len(ground_truth)

def ndcg_at_k(predicted, ground_truth, k):
    dcg = sum((1 / math.log2(i + 2)) for i, t in enumerate(predicted[:k]) if t in ground_truth)
    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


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


def extract_extra_fields(raw_output: str):
    """Extract extra fields (intent_summary, key_signals, etc.) from CoT output."""
    json_str = extract_json_block(raw_output)
    if not json_str:
        return None
    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        return None
    extra = {}
    for key in ("intent_summary", "key_signals", "confidence_note"):
        if key in obj:
            extra[key] = obj[key]
    return extra if extra else None


def process_one(args):
    """Process a single sample (worker function)."""
    idx, sample, retriever, retrieval_mode, rag_candidates, client, model, strategy, system_prompt, user_template, pool_dict, pool_list = args
    query = sample.get("narrative query", "")
    gt_titles = sample.get("merged_result", [])

    # RAG retrieval
    if retrieval_mode == "hybrid":
        rag_results = retriever.hybrid_search(
            query,
            base_top_k=rag_candidates,
            expansion_top_k=max(10, rag_candidates // 2),
            final_top_k=rag_candidates,
        )
    else:
        rag_results = retriever.search(query, top_k=rag_candidates)
    candidates_text = format_candidates(rag_results)

    # Build user prompt with candidates
    user_content = user_template.format(query=query, candidates=candidates_text)

    # LLM call
    raw_output, token_usage = call_llm(client, model, system_prompt, user_content)

    if not raw_output:
        return {
            "sample_idx": idx, "query": query, "ground_truth": gt_titles,
            "n_gt": len(gt_titles), "strategy": strategy, "model": model,
            "raw_output": None, "parse_status": "failed",
            "n_recommended": 0, "recommendations": [], "metrics": {},
            "extra": None, "token_usage": token_usage,
        }

    recs, parse_status = parse_recommendations(raw_output)
    gt_lower = {t.lower() for t in gt_titles}

    for rec in recs:
        aligned = align_title(rec["title"], pool_dict, pool_list)
        rec["aligned_title"] = aligned or ""
        rec["in_pool"] = aligned is not None
        rec["is_hit"] = (aligned is not None and aligned.lower() in gt_lower)

    # Metrics
    pred_lower = [(r["aligned_title"] or r["title"]).lower() for r in recs]
    metrics = {}
    for k in EVAL_K:
        metrics[f"precision@{k}"] = round(precision_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"recall@{k}"] = round(recall_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"ndcg@{k}"] = round(ndcg_at_k(pred_lower, gt_lower, k), 4)

    # Extract extra reasoning fields
    extra = extract_extra_fields(raw_output)

    return {
        "sample_idx": idx,
        "query": query,
        "ground_truth": gt_titles,
        "n_gt": len(gt_titles),
        "strategy": strategy,
        "model": model,
        "raw_output": raw_output,
        "parse_status": parse_status,
        "n_recommended": len(recs),
        "recommendations": recs,
        "metrics": metrics,
        "extra": extra,
        "token_usage": token_usage,
    }


def main():
    parser = argparse.ArgumentParser(description="RAG + LLM Agent evaluation")
    parser.add_argument("--model", required=True, help="Model name (gpt-5.4, gemini-3-flash-preview, deepseek-chat)")
    parser.add_argument("--strategy", required=True, choices=["zero_shot", "few_shot", "cot"])
    parser.add_argument("--backend", required=True, choices=["apiapi", "deepseek"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--input_json", default=INPUT_JSON, help="Path to evaluation JSON dataset")
    parser.add_argument("--max_samples", type=int, default=0, help="If > 0, evaluate only the first N samples")
    parser.add_argument("--rag_candidates", type=int, default=RAG_CANDIDATES, help="Number of retrieved candidates")
    parser.add_argument("--retrieval_mode", choices=["semantic", "hybrid"], default="semantic", help="RAG retrieval mode")
    args = parser.parse_args()

    backend_cfg = BACKENDS[args.backend]
    client = OpenAI(
        api_key=backend_cfg["api_key"],
        base_url=backend_cfg["base_url"],
        default_headers={"User-Agent": "python-httpx/0.28.1"},
    )
    system_prompt, user_template = PROMPTS[args.strategy]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_tag = f"rag_{args.model}_{args.strategy}_{args.retrieval_mode}_k{args.rag_candidates}"
    checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_{run_tag}.json")

    # Load data
    print(f"[Agent] Model: {args.model} | Strategy: {args.strategy} | Workers: {args.workers}")
    with open(args.input_json, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(samples)} samples, {len(pool_list)} candidates")

    # Load RAG retriever
    print("  Loading RAG retriever...")
    from src.rag.retriever import MovieRetriever
    retriever = MovieRetriever.get_instance()
    print(f"  RAG ready — {args.rag_candidates} candidates per query ({args.retrieval_mode})")

    # Resume from checkpoint
    results = []
    done_indices = set()
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        done_indices = {r["sample_idx"] for r in results}
        print(f"  Resuming: {len(results)} done")

    # Build tasks
    tasks = []
    for idx, sample in enumerate(samples):
        if idx in done_indices:
            continue
        tasks.append((idx, sample, retriever, args.retrieval_mode, args.rag_candidates, client, args.model, args.strategy, system_prompt, user_template, pool_dict, pool_list))

    print(f"  Remaining: {len(tasks)} samples\n")
    if not tasks:
        print("All done!")
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {executor.submit(process_one, t): t[0] for t in tasks}
            for future in as_completed(future_map):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"  Error: {e}")
                completed += 1
                if completed % 20 == 0:
                    valid = [r for r in results if r.get("metrics")]
                    if valid:
                        avg_p = sum(r["metrics"].get("precision@10", 0) for r in valid) / len(valid)
                        avg_n = sum(r["metrics"].get("ndcg@10", 0) for r in valid) / len(valid)
                        print(f"  [{len(results)}/{len(samples)}] P@10={avg_p:.4f} NDCG@10={avg_n:.4f}")
                    with open(checkpoint_path, 'w', encoding='utf-8') as f:
                        json.dump(sorted(results, key=lambda x: x["sample_idx"]), f, ensure_ascii=False)

    # Final save
    results = sorted(results, key=lambda x: x["sample_idx"])
    valid = [r for r in results if r.get("metrics")]

    summary = {
        "run_tag": run_tag,
        "method": "RAG + LLM Agent",
        "model": args.model,
        "strategy": args.strategy,
        "backend": args.backend,
        "rag_model": "all-MiniLM-L6-v2",
        "rag_candidates": args.rag_candidates,
        "retrieval_mode": args.retrieval_mode,
        "n_total": len(samples),
        "n_valid": len(valid),
    }
    for k in EVAL_K:
        for metric in ("precision", "recall", "ndcg"):
            key = f"{metric}@{k}"
            vals = [r["metrics"][key] for r in valid if key in r.get("metrics", {})]
            summary[f"avg_{key}"] = round(sum(vals) / len(vals), 4) if vals else 0.0
    summary["parse_ok"] = sum(1 for r in results if r["parse_status"] == "ok")
    summary["parse_partial"] = sum(1 for r in results if r["parse_status"] == "partial")
    summary["parse_failed"] = sum(1 for r in results if r["parse_status"] == "failed")

    # Save
    summary_path = os.path.join(OUTPUT_DIR, f"metrics_{run_tag}.json")
    detail_path = os.path.join(OUTPUT_DIR, f"results_{run_tag}.json")
    csv_path = os.path.join(OUTPUT_DIR, f"results_{run_tag}.csv")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # CSV output
    csv_headers = ["sample_idx", "query_snippet", "strategy", "parse_status", "n_recommended", "n_gt"]
    for k in EVAL_K:
        csv_headers += [f"precision@{k}", f"recall@{k}", f"ndcg@{k}"]
    for i in range(1, 11):
        csv_headers += [f"rec_{i}_title", f"rec_{i}_aligned", f"rec_{i}_hit", f"rec_{i}_reason"]
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        for r in results:
            row = {
                "sample_idx": r["sample_idx"],
                "query_snippet": r["query"][:100],
                "strategy": r.get("strategy", args.strategy),
                "parse_status": r["parse_status"],
                "n_recommended": r["n_recommended"],
                "n_gt": r["n_gt"],
            }
            for k in EVAL_K:
                row[f"precision@{k}"] = r["metrics"].get(f"precision@{k}", "")
                row[f"recall@{k}"] = r["metrics"].get(f"recall@{k}", "")
                row[f"ndcg@{k}"] = r["metrics"].get(f"ndcg@{k}", "")
            for i in range(1, 11):
                if i <= len(r["recommendations"]):
                    rec = r["recommendations"][i-1]
                    row[f"rec_{i}_title"] = rec.get("title", "")
                    row[f"rec_{i}_aligned"] = rec.get("aligned_title", "")
                    row[f"rec_{i}_hit"] = rec.get("is_hit", False)
                    row[f"rec_{i}_reason"] = rec.get("reason", "")
            writer.writerow(row)

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n{'='*50}")
    print(f"  [Agent] {args.model} + {args.strategy} + RAG")
    print(f"{'='*50}")
    print(f"  P@10  = {summary['avg_precision@10']:.4f}")
    print(f"  R@10  = {summary['avg_recall@10']:.4f}")
    print(f"  NDCG@10 = {summary['avg_ndcg@10']:.4f}")
    print(f"  Parse: ok={summary['parse_ok']} partial={summary['parse_partial']} failed={summary['parse_failed']}")
    print(f"\n  Summary → {summary_path}")
    print(f"  Details → {detail_path}")


if __name__ == "__main__":
    main()

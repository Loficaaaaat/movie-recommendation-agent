# -*- coding: utf-8 -*-
"""
Self-Consistency Agent 评测（无 RAG，多次采样 + 投票聚合）
原理: 对同一query高温度采样N次，统计每部电影出现频率，频率最高的top-10作为最终推荐
参考: Wang et al. "Self-Consistency Improves Chain of Thought Reasoning in Language Models" (2022)

用法:
    cd movie_recommendation
    python3 -m src.evaluation.run_sc_eval --model gpt-5.4 --strategy zero_shot --backend apiapi --workers 5 --max_samples 296
"""

import os, re, json, csv, math, time, argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from rapidfuzz import process as fuzz_process, fuzz
from openai import OpenAI

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_JSON = os.path.join(BASE_DIR, "推荐prompt", "OCG_movie_296.json")
CANDIDATE_CSV = os.path.join(BASE_DIR, "推荐prompt", "movie_titles.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "self_consistency")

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

# ── SC Config ──
N_SAMPLES = 5          # Number of sampling passes
TEMPERATURE = 0.8      # Sampling temperature for diversity
FUZZY_THRESHOLD = 85
EVAL_K = [1, 5, 10]
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3


# ══════════════════════════════════════════════
# Generation Prompts (identical to other agents)
# ══════════════════════════════════════════════

GEN_SYSTEM_ZERO_SHOT = """You are a professional movie recommendation expert. Given a user's narrative request, recommend movies from your knowledge that have confirmed IMDB records.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text whatsoever
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
4. year (integer) must exactly match the year in parentheses in title
5. Do not recommend TV series, web shorts, or any film you are uncertain actually exists
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

GEN_USER_ZERO_SHOT = """User's Reddit movie recommendation request:

\"\"\"{query}\"\"\"

Recommend 10 movies that best match this narrative request. Output strictly in the specified JSON format."""


GEN_SYSTEM_FEW_SHOT = """You are a movie recommendation system. Given a user's narrative request, recommend 10 movies that best match it.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text
2. Recommend exactly 10 movies
3. title must strictly follow: "Original English Title (release year)"
4. year integer must exactly match the year in parentheses in title
5. Only recommend films with confirmed IMDB records
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

GEN_USER_FEW_SHOT = """[Example]
User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure."},
    {"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative."},
    {"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear."},
    {"rank": 4, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative."},
    {"rank": 5, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity disintegrates."},
    {"rank": 6, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution."},
    {"rank": 7, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion."},
    {"rank": 8, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman descends into extreme psychological extremity."},
    {"rank": 9, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid descent into madness."},
    {"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction."}
  ]
}

[New Request]
User request: \"\"\"{query}\"\"\"

Recommend 10 movies. Output strictly in the specified format."""


GEN_SYSTEM_COT = """You are a professional recommendation agent purpose-built for Narrative-Driven Movie Recommendation.

[ROLE]
- Deep parsing of narrative intent in free-form user requests
- Mapping subjective narrative needs to matchable objective movie features
- Improving recommendation accuracy through explicit reasoning chains

[MANDATORY OUTPUT RULES]
1. Output only valid JSON at the end, nothing else
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
4. year (integer) must exactly match the year in parentheses in title
5. Only recommend films with confirmed IMDB records
6. Do not recommend TV series, web shorts, or documentary series
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020."""

GEN_USER_COT = """User request: \"\"\"{query}\"\"\"

Follow these steps, then output ONLY the final JSON:

Step 1 | Narrative Decomposition
Extract: emotional tone / genre signals / protagonist archetype / narrative structure / anti-preferences

Step 2 | Deep Intent
One sentence summarizing the user's core emotional need.

Step 3 | Candidate Reasoning
- Generate 12-15 candidates, mark strong/medium match
- Confirmed IMDB records only
- Remove anti-preference conflicts; keep Top 10

Output ONLY the following JSON:
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one sentence tied to the user's deep intent"}
  ]
}"""


GEN_PROMPTS = {
    "zero_shot": (GEN_SYSTEM_ZERO_SHOT, GEN_USER_ZERO_SHOT),
    "few_shot":  (GEN_SYSTEM_FEW_SHOT,  GEN_USER_FEW_SHOT),
    "cot":       (GEN_SYSTEM_COT,       GEN_USER_COT),
}


# ══════════════════════════════════════════════
# Core Functions
# ══════════════════════════════════════════════

def call_llm(client, model, system_prompt, user_content, temperature=None):
    """Returns content string or None."""
    if temperature is None:
        temperature = TEMPERATURE
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": temperature,
                "timeout": REQUEST_TIMEOUT,
            }
            if "deepseek" in model.lower() or "qwen" in model.lower():
                kwargs["extra_body"] = {"enable_thinking": False}
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = getattr(msg, 'content', None) or ''
            return content.strip()
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(5 * (attempt + 1))
            else:
                return None
    return None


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


def aggregate_by_vote(all_recs_lists, pool_dict, pool_list):
    """
    Aggregate N recommendation lists by frequency voting.
    Returns top-10 movies ranked by: (1) frequency, (2) average rank position.
    """
    # Normalize titles via fuzzy matching first
    title_freq = Counter()           # normalized_title -> count
    title_rank_sum = defaultdict(float)  # normalized_title -> sum of ranks
    title_reason = {}                # normalized_title -> best reason

    for recs in all_recs_lists:
        seen_in_this_list = set()
        for rec in recs:
            raw_title = rec["title"]
            # Fuzzy align to candidate pool
            aligned = align_title(raw_title, pool_dict, pool_list)
            key = (aligned or raw_title).lower()

            if key in seen_in_this_list:
                continue
            seen_in_this_list.add(key)

            title_freq[key] += 1
            title_rank_sum[key] += rec["rank"]
            if key not in title_reason:
                title_reason[key] = rec.get("reason", "")

    # Sort by frequency (desc), then average rank (asc)
    ranked = sorted(
        title_freq.keys(),
        key=lambda k: (-title_freq[k], title_rank_sum[k] / title_freq[k])
    )

    top10 = []
    for i, key in enumerate(ranked[:10], 1):
        # Get the display title (aligned or original)
        aligned = align_title(key, pool_dict, pool_list)
        display_title = aligned if aligned else key
        freq = title_freq[key]
        avg_rank = title_rank_sum[key] / freq

        top10.append({
            "rank": i,
            "title": display_title,
            "aligned_title": aligned or "",
            "frequency": freq,
            "avg_rank": round(avg_rank, 2),
            "reason": title_reason.get(key, ""),
        })

    return top10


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


def generate_one_sample(args):
    """Generate N recommendation lists for a single query (all N calls sequential per sample)."""
    idx, sample, client, model, gen_system, gen_user_template, pool_dict, pool_list, n_samples = args
    query = sample.get("narrative query", "")
    gt_titles = sample.get("merged_result", [])

    gen_user = gen_user_template.replace("{query}", query)

    # ── Sample N times ──
    all_recs = []
    successful_samples = 0
    for _ in range(n_samples):
        raw = call_llm(client, model, gen_system, gen_user, temperature=TEMPERATURE)
        if raw:
            recs, status = parse_recommendations(raw)
            if recs:
                all_recs.append(recs)
                successful_samples += 1

    if not all_recs:
        return {"sample_idx": idx, "query": query[:100], "parse_status": "failed",
                "n_recommended": 0, "n_gt": len(gt_titles), "recommendations": [],
                "metrics": {}, "n_successful_samples": 0, "n_total_samples": n_samples}

    # ── Aggregate by voting ──
    final_recs = aggregate_by_vote(all_recs, pool_dict, pool_list)

    # ── Evaluate ──
    gt_lower = {t.lower() for t in gt_titles}
    for rec in final_recs:
        aligned = rec.get("aligned_title", "")
        rec["is_hit"] = (aligned != "" and aligned.lower() in gt_lower)

    pred_lower = [(r.get("aligned_title") or r["title"]).lower() for r in final_recs]
    metrics = {}
    for k in EVAL_K:
        metrics[f"precision@{k}"] = round(precision_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"recall@{k}"] = round(recall_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"ndcg@{k}"] = round(ndcg_at_k(pred_lower, gt_lower, k), 4)

    parse_status = "ok" if len(final_recs) == 10 else ("partial" if final_recs else "failed")

    return {
        "sample_idx": idx,
        "query": query[:100],
        "parse_status": parse_status,
        "n_recommended": len(final_recs),
        "n_gt": len(gt_titles),
        "recommendations": final_recs,
        "metrics": metrics,
        "n_successful_samples": successful_samples,
        "n_total_samples": n_samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Self-Consistency Agent evaluation (N-sample voting)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--strategy", required=True, choices=["zero_shot", "few_shot", "cot"])
    parser.add_argument("--backend", required=True, choices=["apiapi", "deepseek"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = all 296 samples")
    parser.add_argument("--n_samples", type=int, default=N_SAMPLES, help="Number of sampling passes per query")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    backend_cfg = BACKENDS[args.backend]
    client = OpenAI(
        api_key=backend_cfg["api_key"],
        base_url=backend_cfg["base_url"],
        default_headers={"User-Agent": "python-httpx/0.28.1"},
    )
    gen_system, gen_user_template = GEN_PROMPTS[args.strategy]

    run_tag = f"sc_{args.model}_{args.strategy}"
    checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_{run_tag}.json")

    # Load data
    print(f"[Self-Consistency Agent] Model: {args.model} | Strategy: {args.strategy} | N={args.n_samples} | T={args.temperature}")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(samples)} samples, {len(pool_list)} candidates | {args.n_samples} samples/query = {len(samples)*args.n_samples} total API calls")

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
        tasks.append((idx, sample, client, args.model, gen_system, gen_user_template,
                      pool_dict, pool_list, args.n_samples))

    print(f"  Remaining: {len(tasks)} samples\n")

    if tasks:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {executor.submit(generate_one_sample, t): t[0] for t in tasks}
            for future in as_completed(future_map):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"  Error: {e}")
                completed += 1
                if completed % 10 == 0:
                    valid = [r for r in results if r.get("metrics")]
                    if valid:
                        avg_p10 = sum(r["metrics"].get("precision@10", 0) for r in valid) / len(valid)
                        avg_n10 = sum(r["metrics"].get("ndcg@10", 0) for r in valid) / len(valid)
                        print(f"  [{len(results)}/{len(samples)}] P@10={avg_p10:.4f} NDCG@10={avg_n10:.4f}")
                    # Save checkpoint
                    with open(checkpoint_path, 'w', encoding='utf-8') as f:
                        json.dump(sorted(results, key=lambda x: x["sample_idx"]), f, ensure_ascii=False)

    # Final results
    results = sorted(results, key=lambda x: x["sample_idx"])
    valid = [r for r in results if r.get("metrics")]

    avg_samples = sum(r.get("n_successful_samples", 0) for r in valid) / len(valid) if valid else 0

    summary = {
        "run_tag": run_tag,
        "model": args.model,
        "strategy": args.strategy,
        "backend": args.backend,
        "agent_type": "self_consistency",
        "n_samples_per_query": args.n_samples,
        "temperature": args.temperature,
        "n_total": len(samples),
        "n_valid": len(valid),
        "avg_successful_samples": round(avg_samples, 2),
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
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Cleanup checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n{'='*60}")
    print(f"  [SC Agent] {args.model} + {args.strategy} (N={args.n_samples}, T={args.temperature})")
    print(f"{'='*60}")
    print(f"  P@10    = {summary['avg_precision@10']:.4f}")
    print(f"  R@10    = {summary['avg_recall@10']:.4f}")
    print(f"  NDCG@10 = {summary['avg_ndcg@10']:.4f}")
    print(f"  Avg successful samples = {avg_samples:.1f}/{args.n_samples}")
    print(f"  Parse: ok={summary['parse_ok']} partial={summary['parse_partial']} failed={summary['parse_failed']}")
    print(f"\n  Summary → {summary_path}")
    print(f"  Details → {detail_path}")


if __name__ == "__main__":
    main()

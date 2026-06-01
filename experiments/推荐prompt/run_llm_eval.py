# -*- coding: utf-8 -*-
"""
纯 LLM 推荐评测（非交互式，支持并行）
用法:
    python3 run_llm_eval.py --model gpt-5.4 --strategy cot --backend apiapi
    python3 run_llm_eval.py --model deepseek-chat --strategy zero_shot --backend deepseek
    python3 run_llm_eval.py --model gemini-3-flash-preview --strategy few_shot --backend apiapi
"""

import os, re, json, csv, time, math, argparse
from datetime import datetime
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import process as fuzz_process, fuzz
from openai import OpenAI

# ── Paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSON = os.path.join(SCRIPT_DIR, "OCG_movie_296.json")
CANDIDATE_CSV = os.path.join(SCRIPT_DIR, "movie_titles.csv")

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
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3

# ══════════════════════════════════════════════
# Prompt Templates (3 strategies)
# ══════════════════════════════════════════════
SYSTEM_ZERO_SHOT = """You are a professional movie recommendation expert. Given a user's narrative request, recommend movies from your knowledge that have confirmed IMDB records.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text whatsoever
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
   Correct: "Mulholland Dr. (2001)", "The Dark Knight (2008)"
   Wrong: any non-English title, missing year, or wrong format. Use the most common standard IMDB English title.
4. year (integer) must exactly match the year in parentheses in title
5. Do not recommend TV series, web shorts, or any film you are uncertain actually exists
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {
      "rank": 1,
      "title": "Original English Title (year)",
      "year": YYYY,
      "reason": "one-sentence reason that specifically addresses the user's narrative request"
    }
  ]
}"""

USER_ZERO_SHOT = """User's Reddit movie recommendation request:

\"\"\"{query}\"\"\"

Recommend 10 movies that best match this narrative request. Output strictly in the specified JSON format."""


SYSTEM_FEW_SHOT = """You are a movie recommendation system. Given a user's narrative request, recommend 10 movies that best match it.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text
2. Recommend exactly 10 movies
3. title must strictly follow: "Original English Title (release year)"
   Correct: "Persona (1966)", "Inland Empire (2006)"
   Wrong: any non-English title, missing year, or wrong format. Use the most common standard IMDB English title.
4. year integer must exactly match the year in parentheses in title
5. Only recommend films with confirmed IMDB records; do not recommend TV series, web shorts, or films you are uncertain about
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

USER_FEW_SHOT = """[Example 1]
User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure."},
    {"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative."},
    {"rank": 3, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman descends into extreme psychological extremity."},
    {"rank": 4, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid descent into madness."},
    {"rank": 5, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear."},
    {"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative."},
    {"rank": 7, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution."},
    {"rank": 8, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion."},
    {"rank": 9, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity disintegrates."},
    {"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction."}
  ]
}

[Example 2]
User request: "I love 80s sci-fi like Battle Beyond the Stars (1980) and Trancers (1984) — imaginative, futuristic stories."

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Electric Dreams (1984)", "year": 1984, "reason": "Warm 80s sci-fi about technology and human connection."},
    {"rank": 2, "title": "Dreamscape (1984)", "year": 1984, "reason": "Mind-invasion meets future tech."},
    {"rank": 3, "title": "The Ice Pirates (1984)", "year": 1984, "reason": "Space adventure with humor."},
    {"rank": 4, "title": "Miracle Mile (1988)", "year": 1988, "reason": "Pre-apocalyptic tension on the eve of nuclear war."},
    {"rank": 5, "title": "The Final Countdown (1980)", "year": 1980, "reason": "Time travel meets military sci-fi."},
    {"rank": 6, "title": "Spacehunter: Adventures in the Forbidden Zone (1983)", "year": 1983, "reason": "Classic 80s space opera adventure."},
    {"rank": 7, "title": "Krull (1983)", "year": 1983, "reason": "Fantasy-sci-fi hybrid epic adventure."},
    {"rank": 8, "title": "Lifeforce (1985)", "year": 1985, "reason": "Alien invasion and apocalyptic stakes."},
    {"rank": 9, "title": "Runaway (1984)", "year": 1984, "reason": "Robot-crime thriller reflecting 80s anxieties."},
    {"rank": 10, "title": "Enemy Mine (1985)", "year": 1985, "reason": "Humanist exploration through interstellar war."}
  ]
}

[New Request]
User request: \"\"\"{query}\"\"\"

Recommend 10 movies. Output strictly in the specified format."""


SYSTEM_COT = """You are a professional recommendation agent purpose-built for Narrative-Driven Movie Recommendation.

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
5. Candidate pool check: only recommend films with confirmed IMDB records; replace uncertain ones
6. Do not recommend TV series, miniseries, web shorts, or documentary series
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020."""

USER_COT = """[Complete Reasoning Example]

User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Step 1 | Narrative Decomposition
- Emotional tone: disorientation, psychological pressure, uncanny aesthetics
- Genre signals: psychological thriller, surrealism, art-house cinema
- Protagonist archetype: young woman at the edge of identity crisis or reality collapse
- Narrative structure: identity dissolution arc, blurred line between reality and hallucination
- Anti-preferences: mainstream commercial cinema, straightforward linear narrative

Step 2 | Deep Intent
The user needs female identity-dissolution narratives wrapped in surrealist aesthetics.

Step 3 | Candidate Reasoning
Strong match: Persona, Inland Empire, Repulsion, 3 Women, Perfect Blue
Medium match: Antichrist, Le locataire, Suspiria, The Neon Demon, Altered States

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure — the foundational text of identity-dissolution cinema."},
    {"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative where reality and fiction dissolve."},
    {"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear."},
    {"rank": 4, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman in extreme psychological extremity — dark, highly stylized."},
    {"rank": 5, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid identity-loss within everyday space."},
    {"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative."},
    {"rank": 7, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity shatters alongside reality."},
    {"rank": 8, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution."},
    {"rank": 9, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion."},
    {"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction."}
  ]
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
[New Request]

User request: \"\"\"{query}\"\"\"

Follow these steps, then output ONLY the final JSON:

Step 1 | Narrative Decomposition
Extract: emotional tone / genre signals / protagonist archetype / narrative structure / anti-preferences

Step 2 | Deep Intent
One sentence summarizing the user's core emotional need.

Step 3 | Candidate Reasoning (internal, not output)
- 12-15 candidates, mark strong/medium match
- Pool check: confirmed IMDB records only
- Format pre-check: all titles in "Original English Title (year)" format
- Remove anti-preference conflicts; keep Top 10

Output ONLY the following JSON, nothing else:
{
  "recommendations": [
    {
      "rank": 1,
      "title": "Original English Title (year)",
      "year": YYYY,
      "reason": "one sentence tied to the user's deep intent"
    }
  ]
}"""

PROMPTS = {
    "zero_shot": (SYSTEM_ZERO_SHOT, USER_ZERO_SHOT),
    "few_shot":  (SYSTEM_FEW_SHOT,  USER_FEW_SHOT),
    "cot":       (SYSTEM_COT,       USER_COT),
}


# ══════════════════════════════════════════════
# Core Functions
# ══════════════════════════════════════════════
def call_llm(client, model, system_prompt, user_content):
    """Call LLM with retries."""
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
            # Disable thinking for deepseek/qwen models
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


def process_one(args):
    """Process a single sample (worker function)."""
    idx, sample, client, model, system_prompt, user_template, pool_dict, pool_list = args
    query = sample.get("narrative query", "")
    gt_titles = sample.get("merged_result", [])

    user_content = user_template.replace("{query}", query)
    raw_output = call_llm(client, model, system_prompt, user_content)

    if not raw_output:
        return {"sample_idx": idx, "query": query[:100], "parse_status": "failed",
                "n_recommended": 0, "n_gt": len(gt_titles), "recommendations": [], "metrics": {}}

    recs, parse_status = parse_recommendations(raw_output)
    gt_lower = {t.lower() for t in gt_titles}

    for rec in recs:
        aligned = align_title(rec["title"], pool_dict, pool_list)
        rec["aligned_title"] = aligned or ""
        rec["is_hit"] = (aligned is not None and aligned.lower() in gt_lower)

    # Metrics
    pred_lower = [(r["aligned_title"] or r["title"]).lower() for r in recs]
    metrics = {}
    for k in EVAL_K:
        metrics[f"precision@{k}"] = round(precision_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"recall@{k}"] = round(recall_at_k(pred_lower, gt_lower, k), 4)
        metrics[f"ndcg@{k}"] = round(ndcg_at_k(pred_lower, gt_lower, k), 4)

    return {
        "sample_idx": idx,
        "query": query[:100],
        "parse_status": parse_status,
        "n_recommended": len(recs),
        "n_gt": len(gt_titles),
        "recommendations": recs,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Pure LLM recommendation evaluation")
    parser.add_argument("--model", required=True, help="Model name (gpt-5.4, gemini-3-flash-preview, deepseek-chat)")
    parser.add_argument("--strategy", required=True, choices=["zero_shot", "few_shot", "cot"])
    parser.add_argument("--backend", required=True, choices=["apiapi", "deepseek"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--input_json", default=INPUT_JSON, help="Path to evaluation JSON dataset")
    parser.add_argument("--max_samples", type=int, default=0, help="If > 0, evaluate only the first N samples")
    args = parser.parse_args()

    backend_cfg = BACKENDS[args.backend]
    client = OpenAI(
        api_key=backend_cfg["api_key"],
        base_url=backend_cfg["base_url"],
        default_headers={"User-Agent": "python-httpx/0.28.1"},
    )
    system_prompt, user_template = PROMPTS[args.strategy]

    # Output directory
    model_tag = args.model.replace("/", "_").replace(".", "")
    output_dir = os.path.join(SCRIPT_DIR, "..", "results_llm_baseline")
    os.makedirs(output_dir, exist_ok=True)

    run_tag = f"{args.model}_{args.strategy}"
    checkpoint_path = os.path.join(output_dir, f"checkpoint_{run_tag}.json")

    # Load data
    print(f"Model: {args.model} | Strategy: {args.strategy} | Workers: {args.workers}")
    with open(args.input_json, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(samples)} samples, {len(pool_list)} candidates")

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
        tasks.append((idx, sample, client, args.model, system_prompt, user_template, pool_dict, pool_list))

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
        "model": args.model,
        "strategy": args.strategy,
        "backend": args.backend,
        "base_url": backend_cfg["base_url"],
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
    summary_path = os.path.join(output_dir, f"metrics_{run_tag}.json")
    detail_path = os.path.join(output_dir, f"results_{run_tag}.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Cleanup checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n{'='*50}")
    print(f"  {args.model} + {args.strategy}")
    print(f"{'='*50}")
    print(f"  P@10  = {summary['avg_precision@10']:.4f}")
    print(f"  R@10  = {summary['avg_recall@10']:.4f}")
    print(f"  NDCG@10 = {summary['avg_ndcg@10']:.4f}")
    print(f"  Parse: ok={summary['parse_ok']} partial={summary['parse_partial']} failed={summary['parse_failed']}")
    print(f"\n  Summary → {summary_path}")
    print(f"  Details → {detail_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Self-Reflection Agent 评测（无 RAG，Generate→Critique→Refine）
用法:
    cd movie_recommendation
    python3 -m src.evaluation.run_reflect_eval --model gpt-5.4 --strategy zero_shot --backend apiapi --workers 5 --max_samples 30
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
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "self_reflect")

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
# Generation Prompts (same quality as LLM eval)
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


# ══════════════════════════════════════════════
# Critique & Refine Prompts (the Agent's unique ability)
# ══════════════════════════════════════════════

CRITIQUE_SYSTEM = """You are a strict movie recommendation critic. Your job is to evaluate a list of movie recommendations against the user's original request and identify weaknesses."""

CRITIQUE_USER = """Original user request:
\"\"\"{query}\"\"\"

Current recommendations:
{recommendations}

Critically evaluate each recommendation:
1. Does it genuinely match the user's narrative needs (emotional tone, genre, themes)?
2. Are there obvious better alternatives that were missed?
3. Are any recommendations too generic/popular rather than specifically relevant?
4. Are any recommendations duplicating the same niche when variety would serve better?

Provide your critique in this format:
- For each weak recommendation, explain WHY it's weak and suggest a specific better alternative
- Identify 2-3 thematic gaps that the current list misses
- Keep strong recommendations unchanged

Output your analysis as plain text (not JSON)."""


REFINE_SYSTEM = """You are a professional movie recommendation expert. Based on critique feedback, produce an improved final recommendation list.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text whatsoever
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
4. year (integer) must exactly match the year in parentheses in title
5. Do not recommend TV series, web shorts, or any film you are uncertain actually exists
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.
9. Keep strong recommendations from the original list; replace weak ones with better alternatives

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

REFINE_USER = """Original user request:
\"\"\"{query}\"\"\"

Initial recommendations:
{recommendations}

Critique feedback:
{critique}

Based on this critique, produce an improved list of exactly 10 movie recommendations. Keep strong picks, replace weak ones with better alternatives that address the identified gaps. Output strictly in JSON format."""


GEN_PROMPTS = {
    "zero_shot": (GEN_SYSTEM_ZERO_SHOT, GEN_USER_ZERO_SHOT),
    "few_shot":  (GEN_SYSTEM_FEW_SHOT,  GEN_USER_FEW_SHOT),
    "cot":       (GEN_SYSTEM_COT,       GEN_USER_COT),
}


# ══════════════════════════════════════════════
# Core Functions
# ══════════════════════════════════════════════

def call_llm(client, model, system_prompt, user_content):
    """Returns content string or None."""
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


def format_recs_for_critique(recs):
    """Format recommendations list as numbered text for critique prompt."""
    lines = []
    for i, r in enumerate(recs, 1):
        lines.append(f"{i}. {r['title']} - {r.get('reason', '')}")
    return "\n".join(lines)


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
    """Process a single sample: Generate → Critique → Refine."""
    idx, sample, client, model, gen_system, gen_user_template, pool_dict, pool_list = args
    query = sample.get("narrative query", "")
    gt_titles = sample.get("merged_result", [])

    # ── Step 1: Generate initial recommendations ──
    gen_user = gen_user_template.replace("{query}", query)
    raw_gen = call_llm(client, model, gen_system, gen_user)

    if not raw_gen:
        return {"sample_idx": idx, "query": query[:100], "parse_status": "failed",
                "n_recommended": 0, "n_gt": len(gt_titles), "recommendations": [],
                "metrics": {}, "agent_steps": 1}

    initial_recs, gen_status = parse_recommendations(raw_gen)
    if not initial_recs:
        return {"sample_idx": idx, "query": query[:100], "parse_status": "failed",
                "n_recommended": 0, "n_gt": len(gt_titles), "recommendations": [],
                "metrics": {}, "agent_steps": 1}

    # ── Step 2: Critique ──
    recs_text = format_recs_for_critique(initial_recs)
    critique_user = CRITIQUE_USER.replace("{query}", query).replace("{recommendations}", recs_text)
    critique_output = call_llm(client, model, CRITIQUE_SYSTEM, critique_user)

    if not critique_output:
        # If critique fails, use initial recs
        final_recs = initial_recs
        agent_steps = 1
    else:
        # ── Step 3: Refine ──
        refine_user = REFINE_USER.replace("{query}", query).replace("{recommendations}", recs_text).replace("{critique}", critique_output)
        raw_refine = call_llm(client, model, REFINE_SYSTEM, refine_user)

        if raw_refine:
            refined_recs, refine_status = parse_recommendations(raw_refine)
            if refined_recs:
                final_recs = refined_recs
                agent_steps = 3
            else:
                final_recs = initial_recs
                agent_steps = 2
        else:
            final_recs = initial_recs
            agent_steps = 2

    # ── Evaluate ──
    gt_lower = {t.lower() for t in gt_titles}
    for rec in final_recs:
        aligned = align_title(rec["title"], pool_dict, pool_list)
        rec["aligned_title"] = aligned or ""
        rec["is_hit"] = (aligned is not None and aligned.lower() in gt_lower)

    pred_lower = [(r["aligned_title"] or r["title"]).lower() for r in final_recs]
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
        "agent_steps": agent_steps,
    }


def main():
    parser = argparse.ArgumentParser(description="Self-Reflection Agent evaluation (no RAG)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--strategy", required=True, choices=["zero_shot", "few_shot", "cot"])
    parser.add_argument("--backend", required=True, choices=["apiapi", "deepseek"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    backend_cfg = BACKENDS[args.backend]
    client = OpenAI(
        api_key=backend_cfg["api_key"],
        base_url=backend_cfg["base_url"],
        default_headers={"User-Agent": "python-httpx/0.28.1"},
    )
    gen_system, gen_user_template = GEN_PROMPTS[args.strategy]

    run_tag = f"reflect_{args.model}_{args.strategy}"
    checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_{run_tag}.json")

    # Load data
    print(f"[Self-Reflection Agent] Model: {args.model} | Strategy: {args.strategy} | Workers: {args.workers}")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(samples)} samples, {len(pool_list)} candidates in pool")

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
        tasks.append((idx, sample, client, args.model, gen_system, gen_user_template, pool_dict, pool_list))

    print(f"  Remaining: {len(tasks)} samples (each = 3 LLM calls: Generate→Critique→Refine)\n")

    if tasks:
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
                if completed % 10 == 0:
                    valid = [r for r in results if r.get("metrics")]
                    if valid:
                        avg_n5 = sum(r["metrics"].get("ndcg@5", 0) for r in valid) / len(valid)
                        avg_steps = sum(r.get("agent_steps", 0) for r in valid) / len(valid)
                        print(f"  [{len(results)}/{len(samples)}] nDCG@5={avg_n5:.4f} avg_steps={avg_steps:.1f}")
                    with open(checkpoint_path, 'w', encoding='utf-8') as f:
                        json.dump(sorted(results, key=lambda x: x["sample_idx"]), f, ensure_ascii=False)

    # Final
    results = sorted(results, key=lambda x: x["sample_idx"])
    valid = [r for r in results if r.get("metrics")]

    summary = {
        "run_tag": run_tag,
        "model": args.model,
        "strategy": args.strategy,
        "backend": args.backend,
        "agent_type": "self_reflection",
        "n_total": len(samples),
        "n_valid": len(valid),
        "avg_agent_steps": round(sum(r.get("agent_steps", 0) for r in valid) / len(valid), 2) if valid else 0,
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
    print(f"  Self-Reflection Agent: {args.model} + {args.strategy}")
    print(f"{'='*60}")
    print(f"  nDCG@5  = {summary['avg_ndcg@5']:.4f}")
    print(f"  P@5     = {summary['avg_precision@5']:.4f}")
    print(f"  nDCG@10 = {summary['avg_ndcg@10']:.4f}")
    print(f"  Avg steps = {summary['avg_agent_steps']:.1f}")
    print(f"  Parse: ok={summary['parse_ok']} partial={summary['parse_partial']} failed={summary['parse_failed']}")
    print(f"\n  Summary → {summary_path}")
    print(f"  Details → {detail_path}")


if __name__ == "__main__":
    main()

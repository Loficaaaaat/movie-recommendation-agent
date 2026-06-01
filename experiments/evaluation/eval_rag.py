# -*- coding: utf-8 -*-
"""
RAG Agent 评测脚本
------------------
用 OCG_movie_296.json 测试集评测我们的 RAG 推荐系统。
对每条用户请求：RAG 检索 top-10 电影 → 与 ground truth 比较 → 计算指标。

用法:
    cd movie_recommendation
    python3 -m src.evaluation.eval_rag
"""

import os, json, math, csv, re
import numpy as np
from datetime import datetime
from rapidfuzz import process as fuzz_process, fuzz

# ── paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_JSON = os.path.join(BASE_DIR, "推荐prompt", "OCG_movie_296.json")
CANDIDATE_CSV = os.path.join(BASE_DIR, "推荐prompt", "movie_titles.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation_results")

FUZZY_THRESHOLD = 85
TOP_K = 10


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


# ── candidate pool for fuzzy matching ──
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
    """Align ground truth title to candidate pool (more lenient)."""
    aligned = align_title(gt_title, pool_dict, pool_list, threshold=70)
    return aligned if aligned else gt_title


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load test data
    print("Loading test data...")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"  {len(test_data)} test cases loaded")

    # Load candidate pool
    print("Loading candidate pool...")
    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  {len(pool_list)} candidate movies")

    # Load RAG retriever
    print("Loading RAG retriever...")
    from src.rag.retriever import MovieRetriever
    retriever = MovieRetriever.get_instance()

    # Run evaluation
    print(f"\nRunning evaluation on {len(test_data)} queries...\n")
    results = []
    all_p10, all_r10, all_n10 = [], [], []

    for idx, sample in enumerate(test_data):
        query = sample["narrative query"]
        ground_truth_raw = sample.get("merged_result", [])

        # Skip empty ground truth
        if not ground_truth_raw:
            continue

        # Align ground truth to candidate pool
        gt_aligned = set()
        for gt in ground_truth_raw:
            aligned = align_gt_title(gt, pool_dict, pool_list)
            gt_aligned.add(aligned.lower())

        # RAG retrieval
        rag_results = retriever.search(query, top_k=TOP_K)

        # Align RAG results to candidate pool
        predicted_aligned = []
        rec_details = []
        for r in rag_results:
            rag_title = f"{r['title']} ({r['year']})"
            aligned = align_title(rag_title, pool_dict, pool_list)
            if aligned:
                predicted_aligned.append(aligned.lower())
                is_hit = aligned.lower() in gt_aligned
            else:
                predicted_aligned.append(rag_title.lower())
                is_hit = rag_title.lower() in gt_aligned
            rec_details.append({
                "rag_title": r["title"],
                "rag_year": r["year"],
                "rag_score": r["similarity_score"],
                "aligned_title": aligned or rag_title,
                "is_hit": is_hit,
            })

        # Compute metrics
        p10 = precision_at_k(predicted_aligned, gt_aligned, 10)
        r10 = recall_at_k(predicted_aligned, gt_aligned, 10)
        n10 = ndcg_at_k(predicted_aligned, gt_aligned, 10)

        all_p10.append(p10)
        all_r10.append(r10)
        all_n10.append(n10)

        results.append({
            "sample_idx": idx,
            "query": query[:150],
            "n_gt": len(gt_aligned),
            "n_recommended": len(predicted_aligned),
            "precision@10": round(p10, 4),
            "recall@10": round(r10, 4),
            "ndcg@10": round(n10, 4),
            "recommendations": rec_details,
            "ground_truth": ground_truth_raw,
        })

        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{len(test_data)} — "
                  f"avg P@10={np.mean(all_p10):.4f}, R@10={np.mean(all_r10):.4f}, NDCG@10={np.mean(all_n10):.4f}")

    # Summary
    print(f"\n{'='*50}")
    print(f"RAG Agent Evaluation Results ({len(results)} valid samples)")
    print(f"{'='*50}")
    avg_p10 = np.mean(all_p10)
    avg_r10 = np.mean(all_r10)
    avg_n10 = np.mean(all_n10)
    print(f"  Precision@10 = {avg_p10:.4f}")
    print(f"  Recall@10    = {avg_r10:.4f}")
    print(f"  NDCG@10      = {avg_n10:.4f}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Detailed results
    detail_path = os.path.join(OUTPUT_DIR, f"rag_eval_detail_{timestamp}.json")
    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Summary
    summary = {
        "method": "RAG (sentence-transformers + FAISS)",
        "model": "all-MiniLM-L6-v2",
        "n_samples": len(results),
        "top_k": TOP_K,
        "avg_precision@10": round(avg_p10, 4),
        "avg_recall@10": round(avg_r10, 4),
        "avg_ndcg@10": round(avg_n10, 4),
        "per_sample_precision@10": [round(x, 4) for x in all_p10],
        "per_sample_recall@10": [round(x, 4) for x in all_r10],
        "per_sample_ndcg@10": [round(x, 4) for x in all_n10],
    }
    summary_path = os.path.join(OUTPUT_DIR, f"rag_eval_summary_{timestamp}.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n  Detail → {detail_path}")
    print(f"  Summary → {summary_path}")

    return summary


if __name__ == "__main__":
    main()

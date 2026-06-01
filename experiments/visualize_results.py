# -*- coding: utf-8 -*-
"""
完整实验结果可视化：4种方法 × 3模型 × 3策略
生成：热力图、分组柱状图、雷达图、方法对比图
"""

import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

# 中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'PingFang SC']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════
# Data Collection
# ═══════════════════════════════════════

MODELS = ["deepseek-chat", "gemini-3-flash-preview", "gpt-5.4"]
MODEL_LABELS = ["DeepSeek-V3", "Gemini-3-Flash", "GPT-5.4"]
STRATEGIES = ["zero_shot", "few_shot", "cot"]
STRATEGY_LABELS = ["Zero-Shot", "Few-Shot", "CoT"]
METHODS = ["LLM Baseline", "RAG Agent", "Self-Reflection", "Self-Consistency"]

# File paths
METRIC_PATHS = {
    "LLM Baseline": "results_llm_baseline/metrics_{model}_{strategy}.json",
    "RAG Agent": "results/rag_agent_optimized/metrics_rag_{model}_{strategy}_semantic_k30.json",
    "Self-Reflection": "results/self_reflect/metrics_reflect_{model}_{strategy}.json",
    "Self-Consistency": "results/self_consistency/metrics_sc_{model}_{strategy}.json",
}

def load_all_metrics():
    """Load all metrics into structured dict."""
    data = {}
    for method in METHODS:
        data[method] = {}
        for model in MODELS:
            data[method][model] = {}
            for strategy in STRATEGIES:
                path = os.path.join(BASE_DIR, METRIC_PATHS[method].format(model=model, strategy=strategy))
                try:
                    with open(path) as f:
                        metrics = json.load(f)
                    data[method][model][strategy] = {
                        "ndcg@10": metrics.get("avg_ndcg@10", 0),
                        "precision@10": metrics.get("avg_precision@10", 0),
                        "recall@10": metrics.get("avg_recall@10", 0),
                        "ndcg@5": metrics.get("avg_ndcg@5", 0),
                        "precision@5": metrics.get("avg_precision@5", 0),
                        "ndcg@1": metrics.get("avg_ndcg@1", 0),
                        "precision@1": metrics.get("avg_precision@1", 0),
                    }
                except FileNotFoundError:
                    print(f"  [WARN] Missing: {path}")
                    data[method][model][strategy] = {
                        "ndcg@10": 0, "precision@10": 0, "recall@10": 0,
                        "ndcg@5": 0, "precision@5": 0, "ndcg@1": 0, "precision@1": 0,
                    }
    return data


# ═══════════════════════════════════════
# Plot 1: 综合热力图 (nDCG@10)
# ═══════════════════════════════════════

def plot_heatmap(data):
    """4 methods × 9 configurations heatmap."""
    fig, ax = plt.subplots(figsize=(12, 5))
    
    matrix = []
    ylabels = []
    for method in METHODS:
        row = []
        for model in MODELS:
            for strategy in STRATEGIES:
                row.append(data[method][model][strategy]["ndcg@10"])
        matrix.append(row)
        ylabels.append(method)
    
    matrix = np.array(matrix)
    
    xlabels = []
    for ml in MODEL_LABELS:
        for sl in STRATEGY_LABELS:
            xlabels.append(f"{ml}\n{sl}")
    
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0.17, vmax=0.31)
    
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=8, rotation=45, ha='right')
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=11)
    
    # Annotate cells
    for i in range(len(METHODS)):
        for j in range(len(xlabels)):
            val = matrix[i, j]
            color = 'white' if val < 0.21 or val > 0.28 else 'black'
            ax.text(j, i, f"{val:.4f}", ha='center', va='center', fontsize=8, color=color, fontweight='bold')
    
    # Mark best per column
    for j in range(matrix.shape[1]):
        best_i = np.argmax(matrix[:, j])
        ax.add_patch(plt.Rectangle((j-0.5, best_i-0.5), 1, 1, fill=False, edgecolor='red', linewidth=2))
    
    # Add vertical separators between models
    for sep in [3, 6]:
        ax.axvline(x=sep-0.5, color='white', linewidth=3)
    
    plt.colorbar(im, ax=ax, label='nDCG@10', shrink=0.8)
    ax.set_title("nDCG@10 Performance Heatmap: 4 Methods × 3 Models × 3 Strategies", fontsize=13, fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "1_heatmap_ndcg10.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 1_heatmap_ndcg10.png")


# ═══════════════════════════════════════
# Plot 2: 分组柱状图 (按方法分组)
# ═══════════════════════════════════════

def plot_grouped_bars(data):
    """Grouped bar chart comparing methods across model-strategy combos."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
    
    for idx, (model, model_label) in enumerate(zip(MODELS, MODEL_LABELS)):
        ax = axes[idx]
        x = np.arange(len(STRATEGIES))
        width = 0.2
        
        for m_idx, method in enumerate(METHODS):
            vals = [data[method][model][s]["ndcg@10"] for s in STRATEGIES]
            bars = ax.bar(x + (m_idx - 1.5) * width, vals, width, label=method, color=colors[m_idx], alpha=0.85)
            # Add value labels on top
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=6.5, rotation=45)
        
        ax.set_xlabel('')
        ax.set_xticks(x)
        ax.set_xticklabels(STRATEGY_LABELS, fontsize=10)
        ax.set_title(model_label, fontsize=12, fontweight='bold')
        ax.set_ylim(0.15, 0.34)
        ax.axhline(y=0.25, color='gray', linestyle='--', alpha=0.3)
    
    axes[0].set_ylabel('nDCG@10', fontsize=11)
    axes[0].legend(loc='upper left', fontsize=8, framealpha=0.9)
    
    fig.suptitle("Method Comparison by Model: nDCG@10", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "2_grouped_bars_by_model.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 2_grouped_bars_by_model.png")


# ═══════════════════════════════════════
# Plot 3: 方法平均性能对比（含误差棒）
# ═══════════════════════════════════════

def plot_method_comparison(data):
    """Average performance per method with error bars."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    metrics_keys = ["ndcg@10", "precision@10", "recall@10"]
    metric_labels = ["nDCG@10", "Precision@10", "Recall@10"]
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
    
    for ax_idx, (metric_key, metric_label) in enumerate(zip(metrics_keys, metric_labels)):
        ax = axes[ax_idx]
        means = []
        stds = []
        
        for method in METHODS:
            vals = []
            for model in MODELS:
                for strategy in STRATEGIES:
                    vals.append(data[method][model][strategy][metric_key])
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        
        x = np.arange(len(METHODS))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
        
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                   f'{mean:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, fontsize=9, rotation=15, ha='right')
        ax.set_title(metric_label, fontsize=12, fontweight='bold')
        ax.set_ylim(0.1, 0.32)
        ax.grid(axis='y', alpha=0.3)
    
    fig.suptitle("Average Performance Across All Configurations (Mean ± Std)", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "3_method_avg_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 3_method_avg_comparison.png")


# ═══════════════════════════════════════
# Plot 4: 雷达图（每个模型的最佳策略）
# ═══════════════════════════════════════

def plot_radar(data):
    """Radar chart showing multi-metric comparison per method (best config each)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), subplot_kw=dict(polar=True))
    
    metrics_keys = ["ndcg@1", "ndcg@5", "ndcg@10", "precision@10", "recall@10"]
    metric_labels = ["nDCG@1", "nDCG@5", "nDCG@10", "P@10", "R@10"]
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
    
    angles = np.linspace(0, 2 * np.pi, len(metrics_keys), endpoint=False).tolist()
    angles += angles[:1]
    
    for idx, (model, model_label) in enumerate(zip(MODELS, MODEL_LABELS)):
        ax = axes[idx]
        
        for m_idx, method in enumerate(METHODS):
            # Find best strategy for this method+model
            best_ndcg = -1
            best_strategy = STRATEGIES[0]
            for s in STRATEGIES:
                v = data[method][model][s]["ndcg@10"]
                if v > best_ndcg:
                    best_ndcg = v
                    best_strategy = s
            
            values = [data[method][model][best_strategy][k] for k in metrics_keys]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=1.5, label=f"{method}", color=colors[m_idx], markersize=4)
            ax.fill(angles, values, alpha=0.1, color=colors[m_idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=8)
        ax.set_ylim(0, 0.45)
        ax.set_title(model_label, fontsize=11, fontweight='bold', pad=20)
        if idx == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(0.1, -0.1), fontsize=8, ncol=2)
    
    fig.suptitle("Multi-Metric Radar: Best Strategy per Method", fontsize=13, fontweight='bold', y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "4_radar_best_strategy.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 4_radar_best_strategy.png")


# ═══════════════════════════════════════
# Plot 5: 策略效果折线图
# ═══════════════════════════════════════

def plot_strategy_lines(data):
    """Line chart showing how each strategy affects performance across methods."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
    markers = ['o', 's', '^', 'D']
    
    for idx, (model, model_label) in enumerate(zip(MODELS, MODEL_LABELS)):
        ax = axes[idx]
        
        for m_idx, method in enumerate(METHODS):
            vals = [data[method][model][s]["ndcg@10"] for s in STRATEGIES]
            ax.plot(STRATEGY_LABELS, vals, marker=markers[m_idx], linewidth=2, 
                   label=method, color=colors[m_idx], markersize=7)
        
        ax.set_title(model_label, fontsize=12, fontweight='bold')
        ax.set_ylim(0.17, 0.32)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.set_ylabel('nDCG@10', fontsize=11)
            ax.legend(fontsize=8, loc='lower left')
    
    fig.suptitle("Strategy Effect on nDCG@10 by Model", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "5_strategy_lines.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 5_strategy_lines.png")


# ═══════════════════════════════════════
# Plot 6: 最佳配置排名表（Top-10）
# ═══════════════════════════════════════

def plot_ranking_table(data):
    """Horizontal bar chart ranking top configurations."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    all_configs = []
    for method in METHODS:
        for model, ml in zip(MODELS, MODEL_LABELS):
            for strategy, sl in zip(STRATEGIES, STRATEGY_LABELS):
                ndcg = data[method][model][strategy]["ndcg@10"]
                all_configs.append({
                    "label": f"{method} | {ml} | {sl}",
                    "method": method,
                    "ndcg": ndcg,
                })
    
    # Sort and take top 15
    all_configs.sort(key=lambda x: x["ndcg"], reverse=True)
    top = all_configs[:15]
    
    method_colors = {
        "LLM Baseline": '#4C72B0',
        "RAG Agent": '#55A868',
        "Self-Reflection": '#C44E52',
        "Self-Consistency": '#8172B2',
    }
    
    y = range(len(top))
    colors = [method_colors[t["method"]] for t in top]
    labels = [t["label"] for t in top]
    values = [t["ndcg"] for t in top]
    
    bars = ax.barh(y, values, color=colors, alpha=0.85, edgecolor='black', linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('nDCG@10', fontsize=11)
    ax.set_xlim(0.22, 0.32)
    
    for bar, val in zip(bars, values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2, f'{val:.4f}', 
               va='center', fontsize=8.5, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=m, alpha=0.85) for m, c in method_colors.items()]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    ax.set_title("Top-15 Configurations Ranked by nDCG@10", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "6_top15_ranking.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 6_top15_ranking.png")


# ═══════════════════════════════════════
# Plot 7: 方法提升对比 (vs Baseline delta)
# ═══════════════════════════════════════

def plot_improvement_delta(data):
    """Show improvement delta of each agent method vs LLM Baseline."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    agent_methods = ["RAG Agent", "Self-Reflection", "Self-Consistency"]
    colors = ['#55A868', '#C44E52', '#8172B2']
    
    x_labels = []
    for ml in MODEL_LABELS:
        for sl in STRATEGY_LABELS:
            x_labels.append(f"{ml}\n{sl}")
    
    x = np.arange(len(x_labels))
    width = 0.25
    
    for m_idx, method in enumerate(agent_methods):
        deltas = []
        for model in MODELS:
            for strategy in STRATEGIES:
                baseline = data["LLM Baseline"][model][strategy]["ndcg@10"]
                agent = data[method][model][strategy]["ndcg@10"]
                deltas.append((agent - baseline) * 100)  # percentage points
        
        bars = ax.bar(x + (m_idx - 1) * width, deltas, width, label=method, color=colors[m_idx], alpha=0.85)
    
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.5, rotation=45, ha='right')
    ax.set_ylabel('Δ nDCG@10 vs Baseline (percentage points)', fontsize=10)
    ax.set_title("Agent Methods Improvement over LLM Baseline", fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Add separator lines
    for sep in [3, 6]:
        ax.axvline(x=sep-0.5, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "7_improvement_delta.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 7_improvement_delta.png")


# ═══════════════════════════════════════
# Plot 8: 综合总结表格图
# ═══════════════════════════════════════

def plot_summary_table(data):
    """Summary table with key statistics."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis('off')
    
    # Compute summary stats
    headers = ["Method", "Avg nDCG@10", "Best nDCG@10", "Best Config", "Avg P@10", "Avg R@10", "Δ vs Baseline"]
    rows = []
    
    baseline_avg = np.mean([data["LLM Baseline"][m][s]["ndcg@10"] for m in MODELS for s in STRATEGIES])
    
    for method in METHODS:
        all_ndcg = [data[method][m][s]["ndcg@10"] for m in MODELS for s in STRATEGIES]
        all_p10 = [data[method][m][s]["precision@10"] for m in MODELS for s in STRATEGIES]
        all_r10 = [data[method][m][s]["recall@10"] for m in MODELS for s in STRATEGIES]
        
        avg_ndcg = np.mean(all_ndcg)
        best_ndcg = np.max(all_ndcg)
        best_idx = np.argmax(all_ndcg)
        
        # Find best config
        configs = [(m, s) for m in MODELS for s in STRATEGIES]
        best_model, best_strategy = configs[best_idx]
        best_ml = MODEL_LABELS[MODELS.index(best_model)]
        best_sl = STRATEGY_LABELS[STRATEGIES.index(best_strategy)]
        
        delta = (avg_ndcg - baseline_avg) * 100
        delta_str = f"+{delta:.2f}pp" if delta >= 0 else f"{delta:.2f}pp"
        
        rows.append([
            method,
            f"{avg_ndcg:.4f}",
            f"{best_ndcg:.4f}",
            f"{best_ml} + {best_sl}",
            f"{np.mean(all_p10):.4f}",
            f"{np.mean(all_r10):.4f}",
            delta_str,
        ])
    
    table = ax.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.6)
    
    # Style header
    for j in range(len(headers)):
        table[(0, j)].set_facecolor('#2C3E50')
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    # Highlight best row
    best_row = np.argmax([float(r[1]) for r in rows]) + 1
    for j in range(len(headers)):
        table[(best_row, j)].set_facecolor('#D5F5E3')
    
    ax.set_title("Summary: 4 Recommendation Methods Comparison", fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "8_summary_table.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 8_summary_table.png")


# ═══════════════════════════════════════
# Main
# ═══════════════════════════════════════

if __name__ == "__main__":
    print("Loading all metrics...")
    data = load_all_metrics()
    
    print("\nGenerating visualizations:")
    plot_heatmap(data)
    plot_grouped_bars(data)
    plot_method_comparison(data)
    plot_radar(data)
    plot_strategy_lines(data)
    plot_ranking_table(data)
    plot_improvement_delta(data)
    plot_summary_table(data)
    
    print(f"\n{'='*50}")
    print(f"  All figures saved to: {OUTPUT_DIR}/")
    print(f"{'='*50}")

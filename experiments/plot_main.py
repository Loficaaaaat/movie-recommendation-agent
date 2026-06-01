# -*- coding: utf-8 -*-
"""
精美柱状图：3 prompting策略 × 4方法对比
每个子图一个策略，每组4个柱子（LLM Baseline / RAG Agent / Self-Reflection / Self-Consistency）
"""

import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch

# 字体 & 样式
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══ Data ═══
MODELS = ["deepseek-chat", "gemini-3-flash-preview", "gpt-5.4"]
MODEL_LABELS = ["DeepSeek-V3", "Gemini-3-Flash", "GPT-5.4"]
STRATEGIES = ["zero_shot", "few_shot", "cot"]
STRATEGY_LABELS = ["Zero-Shot", "Few-Shot", "Chain-of-Thought"]
METHODS = ["LLM Baseline", "RAG Agent", "Self-Reflection", "Self-Consistency"]

METRIC_PATHS = {
    "LLM Baseline": "results_llm_baseline/metrics_{model}_{strategy}.json",
    "RAG Agent": "results/rag_agent_optimized/metrics_rag_{model}_{strategy}_semantic_k30.json",
    "Self-Reflection": "results/self_reflect/metrics_reflect_{model}_{strategy}.json",
    "Self-Consistency": "results/self_consistency/metrics_sc_{model}_{strategy}.json",
}

def load_ndcg():
    """Load nDCG@10 for all configurations."""
    data = {}
    for method in METHODS:
        data[method] = {}
        for model in MODELS:
            data[method][model] = {}
            for strategy in STRATEGIES:
                path = os.path.join(BASE_DIR, METRIC_PATHS[method].format(model=model, strategy=strategy))
                try:
                    with open(path) as f:
                        m = json.load(f)
                    data[method][model][strategy] = m.get("avg_ndcg@10", 0)
                except FileNotFoundError:
                    data[method][model][strategy] = 0
    return data


def make_plot(data):
    # ═══ 配色方案（柔和学术风） ═══
    COLORS = {
        "LLM Baseline":    "#A8B6C5",   # 浅灰蓝（基线淡化）
        "RAG Agent":       "#7BC8A4",   # 薄荷绿
        "Self-Reflection": "#F4A261",   # 暖橙
        "Self-Consistency":"#264653",   # 深青（主角突出）
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), dpi=150)
    fig.patch.set_facecolor('#FAFAFA')
    
    width = 0.18
    x = np.arange(len(MODELS))
    
    for s_idx, (strategy, strategy_label) in enumerate(zip(STRATEGIES, STRATEGY_LABELS)):
        ax = axes[s_idx]
        ax.set_facecolor('#FAFAFA')
        
        for m_idx, method in enumerate(METHODS):
            vals = [data[method][model][strategy] for model in MODELS]
            offset = (m_idx - 1.5) * width
            bars = ax.bar(x + offset, vals, width * 0.92, 
                         label=method if s_idx == 0 else "",
                         color=COLORS[method], 
                         edgecolor='white', linewidth=0.6,
                         zorder=3)
            
            # 数值标注（仅标注最高的）
            for i, (bar, val) in enumerate(zip(bars, vals)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=6.8,
                       color='#2C3E50', fontweight='medium')
        
        # 样式
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_LABELS, fontsize=10, fontweight='medium')
        ax.set_ylim(0.15, 0.33)
        ax.set_yticks(np.arange(0.15, 0.34, 0.03))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.2f}'))
        ax.tick_params(axis='y', labelsize=8.5)
        
        # 网格线
        ax.grid(axis='y', color='#E0E0E0', linestyle='-', linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        
        # 去掉上和右边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#BDBDBD')
        ax.spines['bottom'].set_color('#BDBDBD')
        
        # 子图标题
        ax.set_title(strategy_label, fontsize=12.5, fontweight='bold', color='#2C3E50', pad=12)
        
        if s_idx == 0:
            ax.set_ylabel('nDCG@10', fontsize=11, color='#2C3E50', labelpad=8)
    
    # 全局图例 (底部居中)
    legend_elements = [Patch(facecolor=COLORS[m], edgecolor='white', label=m) for m in METHODS]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10,
              frameon=True, fancybox=True, shadow=False, 
              edgecolor='#E0E0E0', facecolor='white',
              bbox_to_anchor=(0.5, -0.02))
    
    # 全局标题
    fig.suptitle('Recommendation Agent Performance Comparison (nDCG@10)',
                fontsize=14, fontweight='bold', color='#1A1A2E', y=0.98)
    
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    out_path = os.path.join(OUTPUT_DIR, "main_comparison.png")
    plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='#FAFAFA')
    plt.close()
    print(f"✓ Saved: {out_path}")


if __name__ == "__main__":
    data = load_ndcg()
    make_plot(data)

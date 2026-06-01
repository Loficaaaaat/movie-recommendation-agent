#!/bin/bash
cd /Users/ryanwang/Desktop/数据科学实践/推荐Agent/movie_recommendation/推荐prompt

OUTDIR="../results_llm_baseline"

# GPT-5.4: zero_shot, few_shot (cot already done)
python3 run_llm_eval.py --model gpt-5.4 --strategy zero_shot --backend apiapi --workers 5 > "$OUTDIR/log_gpt54_zero.txt" 2>&1 &
python3 run_llm_eval.py --model gpt-5.4 --strategy few_shot --backend apiapi --workers 5 > "$OUTDIR/log_gpt54_few.txt" 2>&1 &

# Gemini: zero_shot, few_shot (cot already done)
python3 run_llm_eval.py --model gemini-3-flash-preview --strategy zero_shot --backend apiapi --workers 5 > "$OUTDIR/log_gemini_zero.txt" 2>&1 &
python3 run_llm_eval.py --model gemini-3-flash-preview --strategy few_shot --backend apiapi --workers 5 > "$OUTDIR/log_gemini_few.txt" 2>&1 &

# DeepSeek: all 3 strategies
python3 run_llm_eval.py --model deepseek-chat --strategy zero_shot --backend deepseek --workers 5 > "$OUTDIR/log_ds_zero.txt" 2>&1 &
python3 run_llm_eval.py --model deepseek-chat --strategy few_shot --backend deepseek --workers 5 > "$OUTDIR/log_ds_few.txt" 2>&1 &
python3 run_llm_eval.py --model deepseek-chat --strategy cot --backend deepseek --workers 5 > "$OUTDIR/log_ds_cot.txt" 2>&1 &

echo "All 7 experiments launched!"
jobs -l
wait
echo "All experiments completed!"

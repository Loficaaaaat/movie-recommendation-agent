#!/bin/bash
# Run all RAG+Agent experiments (3 models × 3 strategies)
# Usage: cd movie_recommendation && bash run_all_agent_experiments.sh

set -e
cd "$(dirname "$0")"

echo "=== RAG+Agent Evaluation: 3 models × 3 strategies ==="
echo ""

# DeepSeek (backend: deepseek)
python3 -m src.evaluation.run_agent_eval --model deepseek-chat --strategy zero_shot --backend deepseek --workers 5 &
python3 -m src.evaluation.run_agent_eval --model deepseek-chat --strategy few_shot  --backend deepseek --workers 5 &
python3 -m src.evaluation.run_agent_eval --model deepseek-chat --strategy cot       --backend deepseek --workers 5 &

# GPT-5.4 (backend: apiapi)
python3 -m src.evaluation.run_agent_eval --model gpt-5.4 --strategy zero_shot --backend apiapi --workers 5 &
python3 -m src.evaluation.run_agent_eval --model gpt-5.4 --strategy few_shot  --backend apiapi --workers 5 &
python3 -m src.evaluation.run_agent_eval --model gpt-5.4 --strategy cot       --backend apiapi --workers 5 &

# Gemini (backend: apiapi)
python3 -m src.evaluation.run_agent_eval --model gemini-3-flash-preview --strategy zero_shot --backend apiapi --workers 5 &
python3 -m src.evaluation.run_agent_eval --model gemini-3-flash-preview --strategy few_shot  --backend apiapi --workers 5 &
python3 -m src.evaluation.run_agent_eval --model gemini-3-flash-preview --strategy cot       --backend apiapi --workers 5 &

echo "All 9 agent experiments launched. Waiting..."
wait
echo ""
echo "=== ALL DONE ==="

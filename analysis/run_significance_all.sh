#!/usr/bin/env bash
set -euo pipefail

# Run significance tests for all valid RELAX + {CONE,QTO,ULTRA} combinations.

datasets=(FB15k237+H NELL995+H ICEWS18+H)
models=(ULTRA)  # CONE QTO ULTRA)

for model in "${models[@]}"; do
  model_lower="${model,,}"
  for dataset in "${datasets[@]}"; do    
    python significance.py \
      --mrr1 "combined-mrr/per_structure_mrr_1_${dataset}_relax.pkl" \
      --mrr2 "combined-mrr/per_structure_mrr_2_${dataset}_${model_lower}.pkl" \
      --mrr_combined "combined-mrr/per_structure_mrr_combined_${dataset}_relax_${model_lower}.pkl" \
      --model_1 RELAX --model_2 "${model}"
  done
done

#!/bin/bash

set -e

# Array of all query types
QUERY_TYPES=("3i")

# Dataset name
DATASET="nellcqahard"

# Ranker type (you can modify this)
RANKER="combined"

# Number of queries (optional, remove --max-queries if you want all)
MAX_QUERIES=1000

# Loop through each query type
for query_type in "${QUERY_TYPES[@]}"
do
    echo "Evaluating query type: $query_type"
    query_evaluation evaluate \
        --dataset $DATASET \
        --query-type $query_type \
        --ranker $RANKER \
        --write-per-query-metrics \
        --max-queries $MAX_QUERIES
done

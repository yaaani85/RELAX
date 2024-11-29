#!/bin/bash

set -e

# Array of all query types
QUERY_TYPES=("2hop" "3hop" "2i" "3i" "2i-1hop" "1hop-2i")

# Dataset name
DATASET="fcqahardfix"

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
        --max-queries $MAX_QUERIES
done

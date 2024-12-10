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

# Base directory for results
RESULTS_DIR="results"

# Loop through each query type
for query_type in "${QUERY_TYPES[@]}"
do
    echo "Evaluating query type: $query_type"
    
    # Create directories for results
    mkdir -p "$RESULTS_DIR/$DATASET/$query_type"
    mkdir -p "$RESULTS_DIR/$query_type"
    
    query_evaluation evaluate \
        --dataset $DATASET \
        --query-type $query_type \
        --ranker $RANKER \
        --write-per-query-metrics \
        --max-queries $MAX_QUERIES \
        --output-file-path "$RESULTS_DIR/$DATASET/$query_type/results_$RANKER.json"
done

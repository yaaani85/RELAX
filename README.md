# Counting Still Counts

<!-- ABOUT THE PROJECT -->
## About The Project


This project corresponds to the paper: "Counting Still Counts: Understanding Neural Complex Query Answering Through Query Relaxation" published at TMLR (2026). If you find our work useful, please use the following citation:

```bibtex
@article{
brunink2026counting,
title={Counting Still Counts: Understanding Neural Complex Query Answering Through Query Relaxation},
author={Yannick Brunink and Daniel Daza and Yunjie He and Michael Cochez},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=YVFxB6bkeC}
}
```


### Rankers
The project implements multiple ranking strategies:
- **InDegreeRanker**: Ranks entities based on how frequently they appear as objects in triples
- **OutDegreeRanker**: Ranks entities based on how frequently they appear as subjects in triples
- **IndegreeGivenRelationRanker**: Considers relationship types when ranking based on incoming edges
- **RELAXedAnchorRanker**: Uses SPARQL queries to rank entities based on relaxed anchor patterns on the train and validation graphs

RELAX, as implemented in the paper uses: [RELAXedAnchorRanker, IndegreeGivenRelationRanker, InDegreeRanker]

## Getting Started

To use this project, you'll need access to a GraphDB and Python 3.8 or higher installed.

### Prerequisites

1. Create a repository in your graph database and note down the repository ID
2. Set up your Python environment:
   ```sh
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/yaaani85/RELAX 
   ```

2. Install the package in development mode
   ```sh
   pip install -e .
   ```
3. Create a dataset in GraphQuerySampler from CQA benchmarks (e.g. FB15K-237)
4. Place them in `datasets/` directory
5. Create a repository in GraphDB for the dataset with the same name as the dataset
6. Add train.nt, validation.nt to GraphDB

## Usage
To evaluate a ranker run e.g.,
```sh
query_evaluation evaluate --dataset harrypotterdev --ranker InDegreeRanker --query_type 1p 
```

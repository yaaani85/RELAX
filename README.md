

<!-- PROJECT LOGO -->
<br />
<div align="center">
    <img src="images/project.png" alt="Logo" width="800" height="800">

  <h3 align="center">Query Evaluation</h3>

  <p align="center">
    A query evaluation tool for determining hardness of datasets
    <br />
    <a href="."><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href=".">View Demo</a>
    ·
    <a href=".">Report Bug</a>
    ·
    <a href=".">Request Feature</a>
  </p>
</div>


<!-- ABOUT THE PROJECT -->
## About The Project

This project provides a suite of query evaluation tools for analyzing and determining the hardness of datasets. 

### Rankers
The project implements multiple ranking strategies:
- **InDegreeRanker**: Ranks entities based on how frequently they appear as objects in train and validation graphs    
- **OutDegreeRanker**: Ranks entities based on how frequently they appear as subjects in train and validation graphs
- **IndegreeGivenRelationRanker**: Considers relationship types when ranking based on incoming edges in train and validation graphs
- **RelaxedAnchorRanker**: Uses SPARQL queries to rank entities based on relaxed anchor patterns on the train and validation graphs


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
   git clone https://github.com/yourusername/query-evaluation.git
   ```

2. Install the package in development mode
   ```sh
   pip install -e .
   ```
3. TODO: write GQS STEPS @M
4. Ensure dataset files are present in `datasets/` directory
5. Create a repository in GraphDB for the dataset
6. Copy `.env_example` to create your own `.env` file:
   ```bash
   cp .env_example .env
   ```
7. Configure your database connection by setting environment variables in `.env` file:
   ```sh
   GRAPH_DB_REPO_ID=your_repo_id
   GRAPH_DB_URL=http://localhost:7200
   ```

## Usage
To evaluate all rankers on a dummy dataset
```sh
query_evaluation evaluate --dataset harrypotterdev --repository-id harrypotterdev
```

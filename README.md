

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



### Built With

This section should list any major frameworks/libraries used to bootstrap your project. Leave any add-ons/plugins for the acknowledgements section. Here are a few examples.



<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- GETTING STARTED -->
## Getting Started

This is an example of how you may give instructions on setting up your project locally.
To get a local copy up and running follow these simple example steps.

### Installation

_Below is an example of how you can instruct your audience on installing and setting up your app. This template doesn't rely on any external dependencies or services._


1. Clone repo
   ```sh
   pip install -e .
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

// ... existing logo and intro section ...

## About The Project

This project provides a suite of query evaluation tools for analyzing and determining the hardness of datasets. It includes several ranking algorithms for evaluating query patterns in knowledge graphs.

### Rankers
The project implements multiple ranking strategies:
- **InDegreeRanker**: Ranks entities based on how frequently they appear as objects in triples
- **OutDegreeRanker**: Ranks entities based on how frequently they appear as subjects in triples
- **IndegreeGivenRelationRanker**: Considers relationship types when ranking based on incoming edges
- **RelaxedAnchorRanker**: Uses SPARQL queries to rank entities based on relaxed anchor patterns

### Built With

* Python 3.8+
* PyTorch
* RDFlib
* SPARQL

// ... existing sections ...

## Getting Started

To use this project, you'll need access to a graph database and Python 3.8 or higher installed.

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
6. Configure your database connection by setting environment variables in `.env` file:
   ```sh
   GRAPH_DB_REPO_ID=your_repo_id
   GRAPH_DB_URL=http://localhost:7200
   ```

## Usage


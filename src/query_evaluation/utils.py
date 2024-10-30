from pathlib import Path
from typing import Dict
from typing import TypeVar

from gqs.mapping import RelationMapper, EntityMapper

from query_evaluation.graph.graph import HashVertexGraph
from query_evaluation.evaluation import Metrics


def save_results_to_file(metrics: Dict[str, Metrics], output_path: str | Path) -> None:
    """
    Save evaluation metrics to a JSON file.
    
    Args:
        metrics: Dictionary mapping ranker names to their metrics
        output_path: Path where to save the results
    """
    # Convert metrics to JSON-serializable format
    serializable_metrics = {
        ranker_name: metric.metrics  # Use the internal metrics dictionary
        for ranker_name, metric in metrics.items()
    }
    
    # Ensure output directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save results
    import json
    with open(output_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    print(f"Results saved to {output_path}")



T = TypeVar('T')
U = TypeVar('U')

def convert_rdf_to_id_graph(
    rdf_graph: HashVertexGraph[str, str],
    e2id: EntityMapper,
    r2id: RelationMapper
) -> HashVertexGraph[int, int]:
    """Convert a string-based RDF graph to an ID-based graph.
    
    Args:
        rdf_graph: Input graph with string vertices and edges
        e2id: Entity mapper for converting entity strings to IDs
        r2id: Relation mapper for converting relation strings to IDs
        
    Returns:
        Converted graph with integer vertices and edges
        
    Raises:
        ValueError: If RDF graph is None
        RuntimeError: If conversion fails
    """
    if rdf_graph is None:
        raise ValueError("RDF graph cannot be None")
        
    converted: HashVertexGraph[int, int] = HashVertexGraph()
    
    try:
        for s in rdf_graph.get_vertices():
            converted.add_vertex(e2id.lookup(s))

        for s in rdf_graph.get_vertices():
            for p, o in rdf_graph.iterate_outgoing_edges_label_and_target(s):
                s_id = e2id.lookup(s)
                p_id = r2id.lookup(p)
                o_id = e2id.lookup(o)
                converted.add_edge(s_id, o_id, p_id)
        return converted
    except Exception as e:
        raise RuntimeError(f"Failed to convert RDF graph: {str(e)}")
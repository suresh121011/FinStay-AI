"""Query interface for the knowledge graph."""

import logging
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


def find_shortest_path(
    graph: nx.Graph, entity1: str, entity2: str
) -> list[str] | None:
    """Find shortest path between two entities."""
    try:
        if entity1 in graph and entity2 in graph:
            path = nx.shortest_path(graph, entity1, entity2)
            return path
    except nx.NetworkXNoPath:
        pass
    return None


def get_entity_neighborhood(
    graph: nx.Graph, entity: str, depth: int = 2
) -> dict[str, Any]:
    """Get the neighborhood of an entity up to a certain depth."""
    if entity not in graph:
        return {"entity": entity, "found": False}

    node_data = dict(graph.nodes[entity])
    neighbors = {}

    # BFS up to depth
    visited = {entity}
    queue = [(entity, 0)]

    while queue:
        current, d = queue.pop(0)
        if d >= depth:
            continue

        for neighbor in graph.neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                edge_data = dict(graph.edges[current, neighbor])
                neighbor_data = dict(graph.nodes[neighbor])
                neighbors[neighbor] = {
                    "type": neighbor_data.get("type", "unknown"),
                    "relation": edge_data.get("relation", "related"),
                    "depth": d + 1,
                }
                queue.append((neighbor, d + 1))

    return {
        "entity": entity,
        "found": True,
        "attributes": node_data,
        "neighbors": neighbors,
        "total_connections": len(neighbors),
    }


def find_cross_domain_connections(graph: nx.Graph) -> list[dict]:
    """Find entities that connect finance and hotel domains."""
    connections = []

    for node, data in graph.nodes(data=True):
        domains = data.get("domains", "")
        if "finance" in domains and "hotel" in domains:
            neighbors = list(graph.neighbors(node))
            connections.append({
                "entity": node,
                "type": data.get("type", "unknown"),
                "connections": len(neighbors),
                "domains": domains,
            })

    # Also find nodes that bridge domains via edges
    for u, v, edge_data in graph.edges(data=True):
        if edge_data.get("relation") == "cross_domain_connection":
            connections.append({
                "entity": f"{u} ↔ {v}",
                "type": "cross_domain_bridge",
                "shared": edge_data.get("shared_entities", ""),
                "weight": edge_data.get("weight", 1),
            })

    return connections


def get_central_entities(graph: nx.Graph, top_k: int = 10) -> list[dict]:
    """Get the most central (important) entities in the graph."""
    if graph.number_of_nodes() == 0:
        return []

    # Use degree centrality for speed
    centrality = nx.degree_centrality(graph)

    sorted_entities = sorted(
        centrality.items(), key=lambda x: x[1], reverse=True
    )[:top_k]

    results = []
    for entity, score in sorted_entities:
        node_data = graph.nodes[entity]
        results.append({
            "entity": entity,
            "type": node_data.get("type", "unknown"),
            "centrality": round(score, 4),
            "connections": graph.degree(entity),
        })

    return results

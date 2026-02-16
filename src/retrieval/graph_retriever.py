"""Knowledge graph-based retrieval for entity and relationship queries."""

import logging

import networkx as nx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Retrieves information from the knowledge graph."""

    def __init__(self, graph: nx.Graph | None = None):
        self.graph = graph or nx.Graph()

    def set_graph(self, graph: nx.Graph) -> None:
        """Set the knowledge graph."""
        self.graph = graph

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[Document]:
        """Search the knowledge graph for relevant entities and relations."""
        if not self.graph or self.graph.number_of_nodes() == 0:
            return []

        query_lower = query.lower()
        results: list[Document] = []

        # Find matching nodes
        matching_nodes = []
        for node, data in self.graph.nodes(data=True):
            node_lower = str(node).lower()
            if any(term in node_lower for term in query_lower.split()):
                matching_nodes.append((node, data))

        # For each matching node, collect its neighborhood context
        for node, data in matching_nodes[:top_k]:
            context_parts = [f"Entity: {node}"]
            context_parts.append(f"Type: {data.get('type', 'unknown')}")

            if "domain" in data:
                context_parts.append(f"Domain: {data['domain']}")

            # Get connected entities
            neighbors = list(self.graph.neighbors(node))
            if neighbors:
                relations = []
                for neighbor in neighbors:
                    edge_data = self.graph.edges[node, neighbor]
                    rel_type = edge_data.get("relation", "related_to")
                    relations.append(f"  - {rel_type} → {neighbor}")
                context_parts.append("Relationships:")
                context_parts.extend(relations)

            # Get node properties
            for key, value in data.items():
                if key not in ("type", "domain"):
                    context_parts.append(f"{key}: {value}")

            doc = Document(
                page_content="\n".join(context_parts),
                metadata={
                    "source": "knowledge_graph",
                    "entity": str(node),
                    "entity_type": data.get("type", "unknown"),
                    "retrieval_method": "graph",
                    "num_connections": len(neighbors),
                },
            )
            results.append(doc)

        logger.info(f"Graph retriever found {len(results)} matching entities")
        return results

    def get_entity_context(self, entity_name: str, depth: int = 2) -> str:
        """Get rich context about an entity from the graph, up to N hops."""
        if entity_name not in self.graph:
            return ""

        visited = set()
        context_lines = []
        self._traverse(entity_name, depth, visited, context_lines, 0)
        return "\n".join(context_lines)

    def _traverse(
        self,
        node: str,
        max_depth: int,
        visited: set,
        lines: list[str],
        current_depth: int,
    ) -> None:
        """Recursive BFS traversal of graph neighborhood."""
        if current_depth > max_depth or node in visited:
            return

        visited.add(node)
        indent = "  " * current_depth
        node_data = self.graph.nodes[node]
        lines.append(f"{indent}{node} ({node_data.get('type', '?')})")

        for neighbor in self.graph.neighbors(node):
            if neighbor not in visited:
                edge_data = self.graph.edges[node, neighbor]
                rel = edge_data.get("relation", "related_to")
                lines.append(f"{indent}  --[{rel}]--> {neighbor}")
                self._traverse(neighbor, max_depth, visited, lines, current_depth + 1)

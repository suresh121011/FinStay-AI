"""Knowledge graph builder using NetworkX."""

import logging
import json
from pathlib import Path

import networkx as nx
from langchain_core.documents import Document

from src.knowledge_graph.entity_extractor import extract_entities, extract_relationships

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """Builds and manages a knowledge graph from documents."""

    def __init__(self):
        self.graph = nx.Graph()
        self._entity_count = 0
        self._relationship_count = 0

    def build_from_documents(self, documents: list[Document]) -> nx.Graph:
        """Build knowledge graph from a list of documents."""
        all_entities = []
        all_relationships = []

        for doc in documents:
            entities = extract_entities(doc)
            relationships = extract_relationships(doc, entities)
            all_entities.extend(entities)
            all_relationships.extend(relationships)

        # Add entities as nodes
        for entity in all_entities:
            self._add_entity(entity)

        # Add relationships as edges
        for rel in all_relationships:
            self._add_relationship(rel)

        # Add cross-domain connections
        self._add_cross_domain_edges()

        logger.info(
            f"Knowledge graph built: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )
        return self.graph

    def _add_entity(self, entity: dict) -> None:
        """Add an entity node to the graph."""
        name = entity["name"]
        if self.graph.has_node(name):
            # Update existing node with additional attributes
            existing = self.graph.nodes[name]
            domains = set(existing.get("domains", "").split(","))
            domains.add(entity.get("domain", ""))
            existing["domains"] = ",".join(d for d in domains if d)
            sources = set(existing.get("sources", "").split(","))
            sources.add(entity.get("source", ""))
            existing["sources"] = ",".join(s for s in sources if s)
        else:
            self.graph.add_node(
                name,
                type=entity["type"],
                domain=entity.get("domain", ""),
                domains=entity.get("domain", ""),
                sources=entity.get("source", ""),
            )
            self._entity_count += 1

    def _add_relationship(self, rel: dict) -> None:
        """Add a relationship edge to the graph."""
        source = rel["source"]
        target = rel["target"]

        if not self.graph.has_node(source) or not self.graph.has_node(target):
            return

        if self.graph.has_edge(source, target):
            # Add relationship type if new
            existing = self.graph.edges[source, target]
            relations = set(existing.get("relation", "").split(","))
            relations.add(rel["relation"])
            existing["relation"] = ",".join(r for r in relations if r)
            existing["weight"] = existing.get("weight", 1) + 1
        else:
            self.graph.add_edge(
                source, target,
                relation=rel["relation"],
                weight=1,
            )
            self._relationship_count += 1

    def _add_cross_domain_edges(self) -> None:
        """Add edges connecting finance and hotel domain entities."""
        finance_companies = [
            n for n, d in self.graph.nodes(data=True)
            if d.get("type") == "COMPANY" and "finance" in d.get("domains", "")
        ]
        hotel_entities = [
            n for n, d in self.graph.nodes(data=True)
            if "hotel" in d.get("domains", "")
        ]

        # Connect hotel companies to financial metrics they share
        for fc in finance_companies:
            for he in hotel_entities:
                if fc != he and not self.graph.has_edge(fc, he):
                    # Check if they share common neighbors (metrics, concepts)
                    fc_neighbors = set(self.graph.neighbors(fc))
                    he_neighbors = set(self.graph.neighbors(he))
                    shared = fc_neighbors & he_neighbors
                    if shared:
                        self.graph.add_edge(
                            fc, he,
                            relation="cross_domain_connection",
                            shared_entities=",".join(list(shared)[:5]),
                            weight=len(shared),
                        )

    def get_graph_stats(self) -> dict:
        """Get statistics about the knowledge graph."""
        type_counts = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_types": type_counts,
            "density": round(nx.density(self.graph), 4),
            "connected_components": nx.number_connected_components(self.graph),
        }

    def save_graph(self, path: Path) -> None:
        """Save graph to JSON for persistence."""
        data = nx.node_link_data(self.graph)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Graph saved to {path}")

    def load_graph(self, path: Path) -> nx.Graph:
        """Load graph from JSON."""
        if path.exists():
            data = json.loads(path.read_text())
            self.graph = nx.node_link_graph(data)
            logger.info(
                f"Graph loaded: {self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges"
            )
        return self.graph

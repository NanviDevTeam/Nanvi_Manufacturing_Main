"""Dynamic specification recommendations sourced only from graph records."""
from collections import defaultdict
import json
import re

from .knowledge_graph import KnowledgeGraph

FIELD_ENTITY_TYPES = {
    "material": {"MATERIAL"},
    "process": {"MANUFACTURING_PROCESS"},
    "machine": {"MACHINE"},
    "supplier": {"SUPPLIER"},
    "cost": {"COST_RECORD"},
    "inspection": {"INSPECTION_METHOD", "ENGINEERING_STANDARD"},
}


class RecommendationEngine:
    def __init__(self, graph):
        self.graph = graph

    @staticmethod
    def _search_text(entity):
        return " ".join([
            entity.get("entity_name", ""),
            entity.get("description", ""),
            json.dumps(entity.get("properties", {})),
        ]).casefold()

    def recommend(self, field, query="", anchor_entity_ids=None, limit=20):
        field = field.casefold().strip()
        entity_types = FIELD_ENTITY_TYPES.get(field)
        if not entity_types:
            raise ValueError(f"Unsupported specification field: {field}")
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        tokens = set(re.findall(r"[a-z0-9]+", query.casefold()))
        anchors = set(anchor_entity_ids or [])

        all_entities = self.graph.store.select("engineering_entities")
        entity_by_id = {e["id"]: e for e in all_entities}
        all_relationships = self.graph.store.select("engineering_relationships")
        all_evidence = self.graph.store.select("engineering_evidence")

        rels_by_entity = defaultdict(list)
        for rel in all_relationships:
            rels_by_entity[rel["source_entity_id"]].append(rel)
            if rel["target_entity_id"] != rel["source_entity_id"]:
                rels_by_entity[rel["target_entity_id"]].append(rel)

        evidence_by_entity = defaultdict(list)
        for ev in all_evidence:
            if ev.get("entity_id"):
                evidence_by_entity[ev["entity_id"]].append(ev)

        options = []
        for entity in all_entities:
            if entity["entity_type"] not in entity_types or entity["verification_status"] == "REJECTED":
                continue
            if entity.get("source_status") == "MOCK" and entity.get("verification_status") != "VERIFIED":
                continue
            relationships = rels_by_entity.get(entity["id"], [])
            evidence = evidence_by_entity.get(entity["id"], [])
            related_to_anchor = any(
                relation["source_entity_id"] in anchors or relation["target_entity_id"] in anchors
                for relation in relationships
            )
            text_score = sum(token in self._search_text(entity) for token in tokens)
            relationship_score = int(related_to_anchor) * 4 + len(relationships)
            evidence_score = min(len(evidence), 3)
            score = text_score + relationship_score + evidence_score
            if query and score == 0 and anchors and not related_to_anchor:
                continue
            connected_names = []
            for relation in relationships:
                other_id = (
                    relation["target_entity_id"]
                    if relation["source_entity_id"] == entity["id"]
                    else relation["source_entity_id"]
                )
                other = entity_by_id.get(other_id)
                if other and not (other.get("source_status") == "MOCK" and other.get("verification_status") != "VERIFIED"):
                    connected_names.append({
                        "relationship_type": relation["relationship_type"],
                        "entity_id": other["id"],
                        "entity_name": other["entity_name"],
                        "verification_status": relation["verification_status"],
                    })
            technically_supported = bool(evidence and connected_names) and (
                entity["verification_status"] == "VERIFIED"
                or any(item["verification_status"] == "VERIFIED" for item in connected_names)
            )
            properties = entity.get("properties", {})
            pricing = {
                key: value for key, value in properties.items()
                if any(term in key.casefold() for term in ("price", "rate", "cost", "currency", "valid"))
            }
            options.append({
                "entity_id": entity["id"],
                "name": entity["entity_name"],
                "display_name": entity["entity_name"],
                "entity_type": entity["entity_type"],
                "properties": properties,
                "why": (
                    "Connected to the current graph context."
                    if related_to_anchor else "Matched graph properties or terminology."
                ),
                "relationships": connected_names,
                "evidence": evidence,
                "source_document_id": entity.get("source_document_id"),
                "source_status": entity["source_status"],
                "verification_status": entity["verification_status"],
                "pricing": pricing,
                "technically_supported": technically_supported,
                "_score": score,
            })
        options.sort(key=lambda item: (-item["_score"], item["name"]))
        for option in options:
            option.pop("_score", None)
        return {
            "field": field,
            "options": options[:limit],
            "warnings": [] if options else ["No relevant graph records are available."],
            "graph_source": True,
        }

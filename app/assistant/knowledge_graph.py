"""Validated engineering graph operations over the existing Store abstraction."""
from collections import deque
import datetime as dt
import json
import re

from . import engineering
from .store import Store

ENTITY_TYPES = {
    "COMPONENT", "DRAWING", "MATERIAL", "FEATURE", "DIMENSION", "TOLERANCE",
    "MANUFACTURING_PROCESS", "MACHINE", "TOOL", "SUPPLIER", "INSPECTION_METHOD",
    "COST_RECORD", "ENGINEERING_STANDARD", "BOM_ITEM", "RISK", "WORK_ORDER",
}
RELATIONSHIP_TYPES = {
    "HAS_MATERIAL", "HAS_FEATURE", "HAS_DIMENSION", "HAS_TOLERANCE",
    "MANUFACTURED_USING", "SUITABLE_FOR", "PERFORMED_ON", "REQUIRES_TOOL",
    "INSPECTED_BY", "SUPPLIED_BY", "HAS_COST_RECORD", "DEFINES", "PART_OF",
    "REQUIRES_INSPECTION", "HAS_RISK", "ALTERNATIVE_TO", "DERIVED_FROM",
}
SOURCE_STATUSES = {"MOCK", "PUBLISHED", "USER", "LLM"}
VERIFICATION_STATUSES = {"PENDING_APPROVAL", "INFERRED", "VERIFIED", "REJECTED"}


def normalize_name(value):
    return re.sub(r"\s+", " ", value.strip().casefold())


class KnowledgeGraph:
    def __init__(self, store=None):
        self.store = store or Store()

    def create_entity(self, entity_type, entity_name, properties=None, description="",
                      project_id=None, source_document_id=None, source_status="MOCK",
                      verification_status="PENDING_APPROVAL"):
        entity_type = entity_type.upper()
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unsupported entity type: {entity_type}")
        if not entity_name or not entity_name.strip():
            raise ValueError("Entity name is required")
        if source_status not in SOURCE_STATUSES:
            raise ValueError(f"Unsupported source status: {source_status}")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification status: {verification_status}")
        normalized = normalize_name(entity_name)
        matches = self.store.select(
            "engineering_entities",
            entity_type=entity_type,
            normalized_name=normalized,
        )
        for match in matches:
            if match.get("project_id") == project_id:
                return match
        return self.store.insert("engineering_entities", {
            "entity_type": entity_type,
            "entity_name": entity_name.strip(),
            "normalized_name": normalized,
            "description": description,
            "properties": properties or {},
            "project_id": project_id,
            "source_document_id": source_document_id,
            "source_status": source_status,
            "verification_status": verification_status,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        })

    def get_entity(self, entity_id):
        matches = self.store.select("engineering_entities", id=entity_id)
        return matches[0] if matches else None

    def search_entities(self, name="", entity_type=None, limit=50, offset=0):
        if limit < 1 or limit > 200:
            raise ValueError("limit must be between 1 and 200")
        rows = self.store.select("engineering_entities")
        needle = normalize_name(name) if name else ""
        entity_type = entity_type.upper() if entity_type else None
        rows = [
            row for row in rows
            if (not entity_type or row["entity_type"] == entity_type)
            and (not needle or needle in row["normalized_name"])
        ]
        return rows[offset:offset + limit]

    def create_relationship(self, source_entity_id, relationship_type, target_entity_id,
                            properties=None, source_document_id=None, evidence_id=None,
                            verification_status="PENDING_APPROVAL", approval_status="PENDING"):
        relationship_type = relationship_type.upper()
        if relationship_type not in RELATIONSHIP_TYPES:
            raise ValueError(f"Unsupported relationship type: {relationship_type}")
        if source_entity_id == target_entity_id:
            raise ValueError("Self-referential relationships are not allowed")
        source = self.get_entity(source_entity_id)
        target = self.get_entity(target_entity_id)
        if not source or not target:
            raise ValueError("Both relationship entities must exist")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification status: {verification_status}")
        existing = self.store.select(
            "engineering_relationships",
            source_entity_id=source_entity_id,
            relationship_type=relationship_type,
            target_entity_id=target_entity_id,
        )
        if existing:
            return existing[0]
        return self.store.insert("engineering_relationships", {
            "source_entity_id": source_entity_id,
            "relationship_type": relationship_type,
            "target_entity_id": target_entity_id,
            "properties": properties or {},
            "source_document_id": source_document_id,
            "evidence_id": evidence_id,
            "verification_status": verification_status,
            "approval_status": approval_status,
        })

    def add_evidence(self, evidence_text, entity_id=None, relationship_id=None,
                     source_document_id=None, page_number=None, source_location=None,
                     evidence_type="EXTRACTED", verification_status="PENDING_APPROVAL"):
        if (entity_id is None) == (relationship_id is None):
            raise ValueError("Evidence must belong to exactly one entity or relationship")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification status: {verification_status}")
        return self.store.insert("engineering_evidence", {
            "entity_id": entity_id,
            "relationship_id": relationship_id,
            "source_document_id": source_document_id,
            "evidence_text": evidence_text,
            "page_number": page_number,
            "source_location": source_location,
            "evidence_type": evidence_type,
            "verification_status": verification_status,
        })

    def set_verification(self, entity_id, verification_status, changed_by="system"):
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification status: {verification_status}")
        entity = self.get_entity(entity_id)
        if not entity:
            return None
        versions = self.store.select("engineering_entity_versions", entity_id=entity_id)
        self.store.insert("engineering_entity_versions", {
            "entity_id": entity_id,
            "version_number": len(versions) + 1,
            "previous_properties": entity.get("properties", {}),
            "new_properties": entity.get("properties", {}),
            "change_reason": f"Verification status changed to {verification_status}",
            "changed_by": changed_by,
            "approval_status": verification_status,
        })
        self.store.update("engineering_entities", entity_id, {
            "verification_status": verification_status,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        return self.get_entity(entity_id)

    def _ensure_catalogue_evidence(self, entity):
        if not self.store.select("engineering_evidence", entity_id=entity["id"]):
            self.add_evidence(
                f"Standard engineering catalogue record for {entity['entity_name']}",
                entity_id=entity["id"], source_document_id="engineering_catalogue",
                evidence_type="PUBLISHED_REFERENCE", verification_status="VERIFIED",
            )

    def connected(self, entity_id, relationship_type=None, direction="both", max_depth=3, limit=100):
        if direction not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be incoming, outgoing, or both")
        if max_depth < 1 or max_depth > 3:
            raise ValueError("max_depth must be between 1 and 3")
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        all_entities = {e["id"]: e for e in self.store.select("engineering_entities")}
        if entity_id not in all_entities:
            return {"entities": [], "relationships": [], "warnings": ["Entity not found"]}
        relationships = self.store.select("engineering_relationships")
        queue, seen, found_relationships = deque([(entity_id, 0)]), {entity_id}, []
        while queue and len(found_relationships) < limit:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for relation in relationships:
                outgoing = relation["source_entity_id"] == current
                incoming = relation["target_entity_id"] == current
                if relationship_type and relation["relationship_type"] != relationship_type.upper():
                    continue
                if direction == "outgoing" and not outgoing:
                    continue
                if direction == "incoming" and not incoming:
                    continue
                if not outgoing and not incoming:
                    continue
                neighbor = relation["target_entity_id"] if outgoing else relation["source_entity_id"]
                found_relationships.append(relation)
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, depth + 1))
                if len(found_relationships) >= limit:
                    break
        return {
            "entities": [all_entities[eid] for eid in seen if eid in all_entities],
            "relationships": found_relationships,
            "warnings": [],
        }

    def retrieve_context(self, query, limit=20):
        tokens = set(re.findall(r"[a-z0-9]+", query.casefold()))
        candidates = []
        for entity in self.store.select("engineering_entities"):
            if entity.get("verification_status") == "REJECTED":
                continue
            if entity.get("source_status") == "MOCK" and entity.get("verification_status") != "VERIFIED":
                continue
            haystack = " ".join([
                entity.get("entity_name", ""),
                entity.get("description", ""),
                json.dumps(entity.get("properties", {})),
            ]).casefold()
            score = sum(token in haystack for token in tokens)
            if score:
                candidates.append((score, entity))
        candidates.sort(key=lambda item: (-item[0], item[1]["entity_name"]))
        selected = [entity for _, entity in candidates[:limit]]
        relationships = []
        selected_ids = {entity["id"] for entity in selected}
        for relationship in self.store.select("engineering_relationships"):
            if relationship["source_entity_id"] in selected_ids or relationship["target_entity_id"] in selected_ids:
                relationships.append(relationship)
        return {
            "entities": selected,
            "relationships": relationships[:limit * 3],
            "warnings": [] if selected else ["No matching graph records"],
        }

    def seed_engineering_reference(self):
        created = {"entities": 0, "relationships": 0}
        material_entities = {}
        for name, properties in engineering.STANDARD_MATERIALS.items():
            before = self.search_entities(name=name, entity_type="MATERIAL", limit=1)
            entity = self.create_entity(
                "MATERIAL", name, properties=properties,
                source_document_id="engineering_catalogue",
                source_status="PUBLISHED", verification_status="VERIFIED",
            )
            self._ensure_catalogue_evidence(entity)
            created["entities"] += int(not before)
            material_entities[name] = entity
        machine_entities = {}
        for name, properties in engineering.STANDARD_MACHINES.items():
            before = self.search_entities(name=name, entity_type="MACHINE", limit=1)
            entity = self.create_entity(
                "MACHINE", name, properties=properties,
                source_document_id="engineering_catalogue",
                source_status="PUBLISHED", verification_status="VERIFIED",
            )
            self._ensure_catalogue_evidence(entity)
            created["entities"] += int(not before)
            machine_entities[name] = entity
        process_entities = {}
        for name in engineering.ALLOWED_OPS:
            before = self.search_entities(name=name, entity_type="MANUFACTURING_PROCESS", limit=1)
            entity = self.create_entity(
                "MANUFACTURING_PROCESS", name,
                source_document_id="engineering_catalogue",
                source_status="PUBLISHED", verification_status="VERIFIED",
            )
            self._ensure_catalogue_evidence(entity)
            created["entities"] += int(not before)
            process_entities[name] = entity
        for supplier in engineering.STANDARD_SUPPLIERS:
            before = self.search_entities(name=supplier["name"], entity_type="SUPPLIER", limit=1)
            supplier_entity = self.create_entity(
                "SUPPLIER", supplier["name"], properties=supplier,
                source_document_id="engineering_catalogue",
                source_status="PUBLISHED", verification_status="VERIFIED",
            )
            self._ensure_catalogue_evidence(supplier_entity)
            created["entities"] += int(not before)
            for material in supplier["materials"]:
                material_entity = material_entities.get(material)
                if material_entity:
                    existing = self.store.select(
                        "engineering_relationships",
                        source_entity_id=material_entity["id"],
                        relationship_type="SUPPLIED_BY",
                        target_entity_id=supplier_entity["id"],
                    )
                    self.create_relationship(
                        material_entity["id"], "SUPPLIED_BY", supplier_entity["id"],
                        source_document_id="engineering_catalogue",
                        verification_status="VERIFIED", approval_status="APPROVED",
                    )
                    created["relationships"] += int(not existing)
        rate = self.create_entity(
            "COST_RECORD", "Standard Shop Rate Card",
            properties=engineering.STANDARD_RATES,
            source_document_id="engineering_catalogue",
            source_status="PUBLISHED", verification_status="VERIFIED",
        )
        self._ensure_catalogue_evidence(rate)
        for material in material_entities.values():
            existing = self.store.select(
                "engineering_relationships",
                source_entity_id=material["id"],
                relationship_type="HAS_COST_RECORD",
                target_entity_id=rate["id"],
            )
            self.create_relationship(
                material["id"], "HAS_COST_RECORD", rate["id"],
                source_document_id="engineering_catalogue",
                verification_status="VERIFIED", approval_status="APPROVED",
            )
            created["relationships"] += int(not existing)
        return created

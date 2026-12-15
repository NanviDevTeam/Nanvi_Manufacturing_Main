"""Master Orchestrator for Engineering Drawing Intelligence.
Runs the multi-agent graph in planned waves:
Wave 0: Extract (Projection, dimensions, GD&T)
Wave 1: Features & Material
Wave 2: Feasibility, Process Routing, Quality Metrology
Wave 3: Cost & Risk
Wave 4: Copilot Synthesis
"""
from __future__ import annotations

import asyncio
from typing import Any

from . import agents


def run_drawing_intelligence_graph(
    context: dict[str, Any],
    emit: Any = None,
) -> dict[str, Any]:
    """Execute the multi-agent intelligence pipeline over a drawing context.
    context keys: 'text', 'dimensions', 'view_boxes', 'project_name', etc.
    """
    state_results: dict[str, Any] = {}

    def _notify(event: dict[str, Any]):
        if emit and callable(emit):
            try:
                emit(event)
            except Exception:
                pass

    _notify({"type": "pipeline_start", "total_waves": 5})

    # Wave 0: Extract
    _notify({"type": "wave_start", "wave": 0, "agents": ["extract"]})
    state_results["extract"] = agents.run_extract_agent(context)

    # Wave 1: Features & Material
    _notify({"type": "wave_start", "wave": 1, "agents": ["features", "material"]})
    state_results["features"] = agents.run_features_agent(context, state_results)
    state_results["material"] = agents.run_material_agent(context, state_results)

    # Wave 2: Feasibility, Process, Quality
    _notify({"type": "wave_start", "wave": 2, "agents": ["feasible", "process", "quality"]})
    state_results["feasible"] = agents.run_feasibility_agent(context, state_results)
    state_results["process"] = agents.run_process_agent(context, state_results)
    state_results["quality"] = agents.run_quality_agent(context, state_results)

    # Wave 3: Cost & Risk
    _notify({"type": "wave_start", "wave": 3, "agents": ["cost", "risk"]})
    state_results["cost"] = agents.run_cost_agent(context, state_results)
    state_results["risk"] = agents.run_risk_agent(context, state_results)

    # Wave 4: Copilot
    _notify({"type": "wave_start", "wave": 4, "agents": ["copilot"]})
    copilot_summary = agents.run_copilot_agent(context, state_results)
    state_results["copilot"] = {
        "status": "success",
        "summary": copilot_summary,
    }

    _notify({"type": "pipeline_done", "status": "completed"})

    return {
        "ok": True,
        "agents": state_results,
        "projection": state_results.get("extract", {}).get("projection", {}),
        "gdt": state_results.get("extract", {}).get("gdt_callouts", []),
        "datum_dof": state_results.get("quality", {}).get("datum_reference_frame", {}),
        "material": state_results.get("material", {}),
        "cost": state_results.get("cost", {}),
        "routing": state_results.get("process", {}).get("operations", []),
        "copilot": copilot_summary,
    }

"""Shadow-mode & isolated per-trigger ablation evaluator for Gemini 3.5 Flash-Lite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.gemini_client import SHADOW_LOG_PATH, summarize_shadow_metrics


def evaluate_shadow_ablation(log_path: Path = SHADOW_LOG_PATH) -> dict[str, Any]:
    """Summarize per-trigger acceptance, fixed-vs-broken rate, and cost per fix."""
    summary = summarize_shadow_metrics(log_path)
    recommendations: dict[str, str] = {}
    for trig, stats in (summary.get("triggers") or {}).items():
        acc = float(stats.get("acceptance_rate") or 0.0)
        fixed = int(stats.get("fixed") or 0)
        broken = int(stats.get("broken") or 0)
        if broken > fixed and (fixed + broken) >= 3:
            recommendations[trig] = "remove"
        elif acc >= 0.80 and broken == 0 and fixed > 0:
            recommendations[trig] = "auto_apply_on_agree"
        else:
            recommendations[trig] = "suggest_only"
    summary["recommendations"] = recommendations
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Gemini shadow-mode & ablation metrics.")
    parser.add_argument("--log", type=Path, default=SHADOW_LOG_PATH)
    args = parser.parse_args()
    print(json.dumps(evaluate_shadow_ablation(args.log), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

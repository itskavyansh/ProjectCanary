"""CLI runner for C7 Recorded-Data Replay (SYNTHETIC / PLACEHOLDER THRESHOLDS)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canary_sim import (  # noqa: E402
    replay_adapter as ra,
    state_machine as sm,
    two_node as tn,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Path to recorded .json, .jsonl, or .csv telemetry log.")
    ap.add_argument("--out", required=True, help="Output directory for replay summary, features, and diagnostics.")
    ap.add_argument("--topology", default="auto", choices=["auto", "two_node", "four_node"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "two_node_default.yaml"))
    ap.add_argument("--run-c8", action="store_true", help="Also run C8 StateMachine reduction on replayed windows.")
    args = ap.parse_args()

    cfg = tn.load_two_node_config(args.config)
    c8_cfg = sm.load_config(ROOT / "configs" / "state_machine_default.yaml") if args.run_c8 else None
    result = ra.replay_recorded_log(args.input, cfg, topology=args.topology, c8_cfg=c8_cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result["features_df"].to_csv(out_dir / "replay_features.csv", index=False)
    result["diagnostics_df"].to_csv(out_dir / "replay_diagnostics.csv", index=False)
    if result["state_machine_df"] is not None:
        result["state_machine_df"].to_csv(out_dir / "replay_state_machine.csv", index=False)
    (out_dir / "replay_summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n", encoding="utf-8")
    print(f"C7 replay complete ({result['topology']}, {result['summary']['n_windows']} windows). Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()

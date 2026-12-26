"""Copy reviewed drafts to predictions/locked with hashes. Refuses after kickoff or if any locked file exists."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("slate"); ap.add_argument("--run-id", type=int, required=True); ap.add_argument("--artifact-id", type=int, required=True); ap.add_argument("--note", action="append", default=[]); a = ap.parse_args()
D, L = Path("predictions/drafts") / a.slate, Path("predictions/locked"); now = pd.Timestamp.now(tz="UTC"); p = pd.read_csv(D / "predictions.csv"); k = pd.to_datetime(p.kickoff_utc, utc=True); assert now < k.min(), "game has started"
src = {"official_card": "cards/official_value.csv", "top10_accuracy": "cards/top10_accuracy.csv", "raw_bets": "cards/raw_bets.csv", "strict_consensus": "strict_consensus.csv", "v07_shadow": "v07_shadow.csv", "addon_shadow_card": "addon_v02.csv", "game_shadow": "game_shadow.csv", "context_review": "context_review_final.csv"}
if (D / "price_anchor.csv").exists(): src["price_anchor_shadow"] = "price_anchor.csv"  # shadow card, from v0.1 on
assert not any((L / f"{a.slate}_{n}.csv").exists() for n in src), "already locked"; h = {}
for n, f in src.items(): o = L / f"{a.slate}_{n}.csv"; o.write_bytes((D / f).read_bytes()); h[o.name] = hashlib.sha256(o.read_bytes()).hexdigest()
(L / f"{a.slate}_lock.json").write_text(json.dumps({"locked_at_utc": now.isoformat(), "kickoff_utc": k.min().isoformat(), "prices_observed_utc": [p.observed_at_utc.min(), p.observed_at_utc.max()], "run_id": a.run_id, "artifact_id": a.artifact_id, "models": json.loads((D / "provenance.json").read_text())["manifest"], "notes": a.note, "sha256": h}, indent=2)); print("locked", now, len(h), "files")

"""Put the audited 2026 snapshot back over freshly downloaded data. Args: SNAPSHOT_DIR AUDIT_JSON. Older seasons come from the download."""
import json, sys
from pathlib import Path
import pandas as pd

S, a = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()); assert a["core_pass"]
for n, m in a["source_tables"].items():
    f = Path("data/raw") / f"{n}.parquet"; new = pd.read_parquet(next(S.rglob(f"{n}.parquet"))); old = pd.read_parquet(f)
    if "season" in old:
        assert len(new) == m["rows_2026"] and new.season.eq(2026).all(), n; new = pd.concat([old[old.season.ne(2026)], new], ignore_index=True)
    if len(new) != m["rows"]: print("older seasons changed size:", n, m["rows"], "->", len(new))
    new.to_parquet(f, index=False)
print("audited snapshot restored", a["completed_games"], "games")

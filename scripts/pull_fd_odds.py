"""Pull FanDuel lines from FD Odds API (independent feed, not FanDuel) for named games. Run on request only; makes no picks.
Args: REQUEST_JSON OUTDIR. Request: {"games": ["LAC@MIA"], "week": 16}. Key comes from FD_ODDS_API_KEY and is never printed."""
import json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path
import pandas as pd

BASE = "https://api.fdoddsapi.com"
NAMES = dict(ARI="Arizona Cardinals", ATL="Atlanta Falcons", BAL="Baltimore Ravens", BUF="Buffalo Bills", CAR="Carolina Panthers", CHI="Chicago Bears", CIN="Cincinnati Bengals", CLE="Cleveland Browns", DAL="Dallas Cowboys", DEN="Denver Broncos", DET="Detroit Lions", GB="Green Bay Packers", HOU="Houston Texans", IND="Indianapolis Colts", JAX="Jacksonville Jaguars", KC="Kansas City Chiefs", LAC="Los Angeles Chargers", LAR="Los Angeles Rams", LV="Las Vegas Raiders", MIA="Miami Dolphins", MIN="Minnesota Vikings", NE="New England Patriots", NO="New Orleans Saints", NYG="New York Giants", NYJ="New York Jets", PHI="Philadelphia Eagles", PIT="Pittsburgh Steelers", SEA="Seattle Seahawks", SF="San Francisco 49ers", TB="Tampa Bay Buccaneers", TEN="Tennessee Titans", WAS="Washington Commanders")
# feed market key -> our prop family; anything else is reported and left out
STAT = [(r"passing_(yards|yds)$", "pass_yds"), (r"passing_(tds|touchdowns)$", "pass_tds"), (r"rushing_(yards|yds)$", "rush_yds"), (r"receiving_(yards|yds)$", "rec_yds"), (r"receptions$", "receptions"), (r"sacks?$", "sack_yes")]


def get(path, key, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"x-api-key": key, "accept": "application/json", "user-agent": "wshl-x-props/1.0"}), timeout=20) as r:
                time.sleep(.6); return json.loads(r.read()), r.headers.get("X-Requests-Remaining-Today")
        except urllib.error.HTTPError as e:
            m = re.sub(re.escape(key), "***", e.read().decode(errors="replace"))[:300]
            if e.code in (429, 502, 503) and i < tries - 1 and "daily_limit" not in m: time.sleep(3 * (i + 1)); continue
            raise SystemExit(f"feed error {e.code}: {m}")
        except (urllib.error.URLError, TimeoutError) as e:
            if i == tries - 1: raise SystemExit(f"feed did not answer: {type(e).__name__}")
            time.sleep(3 * (i + 1))


def family(k):
    k = re.sub(r"^player_", "", k); k = re.sub(r"_(alt|alternate|milestones?)$", "", k)
    if re.search(r"plus|_and_|rushing_receiving|passing_rushing|longest|quarter|half", k): return None
    return next((v for p, v in STAT if re.match(p, k) or k == v), None)


def price(s): p = s.get("prices") or [{}]; return p[0].get("american"), p[0].get("changedAt") or p[0].get("updatedAt")
def props_rows(P, asof):
    """Two-way lines and X+ milestones share a market: a line with only an over side is a milestone."""
    M, Z, skip, seen = [], [], {}, set()
    for p in P:
        k = p.get("market", ""); f = family(k)
        if p.get("period", "game") not in ("game", None) or not f: skip[k] = skip.get(k, 0) + 1; continue
        n = (p.get("player") or {}).get("name"); L = {}
        for s in p.get("selections", []):
            o, c = price(s); side = str(s.get("side", "")).lower(); side = {"yes": "over"}.get(side, side); ln = s.get("line")
            if o is None or s.get("status", "open") not in ("open", "active", None): continue
            ln = .5 if ln is None and f == "sack_yes" else ln
            if ln is None: skip[k + ":no line"] = skip.get(k + ":no line", 0) + 1; continue
            L.setdefault(float(ln), {}).setdefault(side, []).append((int(o), c, bool(s.get("main"))))
        for ln, d in L.items():
            ov = sorted(d.get("over", []), key=lambda z: not z[2])  # the selection flagged main first
            if f == "sack_yes":
                if ln in (.5, 1.0) and ov: M.append(dict(player=n, family=f, line=.5, yes_odds=ov[0][0], changed_at=ov[0][1]))
                continue
            if ov and "under" in d: M.append(dict(player=n, family=f, line=ln, over_odds=ov[0][0], under_odds=d["under"][0][0], changed_at=ov[0][1], is_main=ov[0][2])); ov = ov[1:]
            for z in ov: Z.append(dict(player=n, family=f, n=int(ln + .5) if ln % 1 else int(ln), over_odds=z[0], changed_at=z[1]))
    M, Z = pd.DataFrame(M).assign(as_of=asof), pd.DataFrame(Z).assign(as_of=asof)
    if len(M): M = M.drop_duplicates(["player", "family", "line"])
    if len(Z): Z = Z.drop_duplicates(["player", "family", "n"])
    return M, Z, skip


def main():
    key = os.environ.get("FD_ODDS_API_KEY", "").strip()
    if not key: raise SystemExit("FD_ODDS_API_KEY is not set in the repository secrets")
    # shape only, never the key: helps spot a key from another service or a bad paste
    print("key check:", dict(from_fanduelapi_com=key.startswith("fd_"), has_quotes=key[0] in "'\"", has_spaces=bool(re.search(r"\s", key)), looks_like_email="@" in key, has_label=bool(re.search(r"[:=]", key)), shorter_than_16=len(key) < 16))
    q, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); ev, cur = [], None
    while True:
        d, left = get(f"/v1/odds?league=nfl&markets=moneyline,spread,total&limit=50" + (f"&cursor={cur}" if cur else ""), key); ev += d.get("data", []); cur = d.get("next")
        if not cur: break
    (out / "board_raw.json").write_text(json.dumps(ev)); print("feed lists", len(ev), "NFL games; requests left today", left)
    for g in q["games"]:
        a, h = g.split("@"); e = [x for x in ev if (x["event"]["away"]["name"], x["event"]["home"]["name"]) == (NAMES[a], NAMES[h])]
        if len(e) != 1: print(f"NOT FOUND {g}", [(x["event"]["away"]["name"], x["event"]["home"]["name"]) for x in ev][:20]); continue
        e = e[0]; i = e["event"]["id"]; print(f"BEGIN_game_{g}"); print(json.dumps(dict(event=e["event"], markets=[m for m in e["markets"] if m.get("period") == "game"]))[:4000]); print(f"END_game_{g}")
        d, left = get(f"/v1/events/{i}/props", key); P = d["data"]["props"]; (out / f"{a}_{h}_props_raw.json").write_text(json.dumps(d)); M, Z, skip = props_rows(P, d.get("asOf"))
        print(g, "props", len(P), "main", len(M), "alternates", len(Z), "requests left today", left); print("market keys", sorted({p.get("market") for p in P})); print("left out", skip); print("sample", json.dumps(P[0])[:900] if P else None)
        for n, x in (("main", M), ("alt", Z)): x.to_csv(out / f"{a}_{h}_{n}.csv", index=False); print(f"BEGIN_{n}_{g}"); print(x.to_csv(index=False), end=""); print(f"END_{n}_{g}")


if __name__ == "__main__": main()

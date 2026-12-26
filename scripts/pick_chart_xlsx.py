"""Write the NFL pick chart workbook and the no-sweat leg record. Args: chart.pkl out.xlsx legs.csv parlays.json [alt_line_check.csv]"""
import json, pickle, sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L

x, S, rank, per, avg = pickle.load(open(sys.argv[1], "rb")); W = Workbook()
fill = lambda c: PatternFill("solid", bgColor=c, fgColor=c); HEAD, HF, F = Font(name="Arial", bold=True, color="FFFFFF", size=10), fill("1F2A44"), Font(name="Arial", size=10); GOOD, BAD, YEL = fill("CFEBD6"), fill("F6D3D0"), fill("FFFF00")
NAME = dict(qb_pass_yds="Passing yards", qb_pass_tds="Passing TDs", qb_rush_yds="Rushing yards", rb_rush_yds="Rushing yards", rec_yds="Receiving yards", te_rec_yds="Receiving yards", receptions="Receptions", sack_yes="Sack"); ORD = {k: i for i, k in enumerate(NAME)}
x["game"] = x.away_team.replace({"LA": "LAR"}) + " @ " + x.home_team; x["team"] = x.team.replace({"LA": "LAR"}); x["opponent"] = x.opponent.replace({"LA": "LAR"})
FAIR = lambda c: f'=IF({c}>=0.5,-100*{c}/MAX(1-{c},0.005),100*(1-{c})/{c})'; WORTH = lambda p, c: f'=IF({p}="","",IF(NOT(ISNUMBER({p})),"No price",IF({c}*IF({p}>0,1+{p}/100,1+100/ABS({p}))>1,"Better than fair","Pass")))'
ALT = pd.read_csv(sys.argv[5]) if len(sys.argv) > 5 else None; PRICE = {} if ALT is None else {(q.player_display_name, q.prop, float(q.n)): q.over_odds for q in ALT.itertuples()}; price = lambda q: PRICE.get((q.board_name, q.prop, float(q.n)), None if ALT is None else "not offered")
def sheet(name, heads, rows, widths, fmt={}, first=False, freeze="B2", left=(), flt=True):
    ws = W.active if first else W.create_sheet(); ws.title = name; ws.append(heads); [ws.append(r) for r in rows]
    for c in ws[1]: c.font, c.fill, c.alignment = HEAD, HF, Alignment(wrap_text=True, vertical="center", horizontal="left" if c.column == 1 else "center")
    ws.row_dimensions[1].height = 46
    for i, w in enumerate(widths, 1): ws.column_dimensions[L(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            h = heads[c.column - 1]; c.font = F; c.alignment = Alignment(horizontal="left" if c.column == 1 or h in left else "center", vertical="center")
            if h in fmt: c.number_format = fmt[h]
    ws.freeze_panes = freeze
    if flt: ws.auto_filter.ref = ws.dimensions
    return ws
OD = "+0;-0"; txt = lambda v: ", ".join(str(int(z)) if float(z).is_integer() else str(z) for z in v); leg = lambda r: f"{r.board_name} {int(r.n)}+ {NAME[r.prop].lower().replace('tds', 'TDs')}"
T = S.join(x[["last10", "def_rank", "game", "line"]].rename(columns={"line": "main"}), on="i"); T["leg"] = [leg(r) for r in T.itertuples()]; T["skip"] = T.board_name.eq("Matthew Stafford")
T = T[T.chance.notna()].sort_values(["w"], ascending=False).drop_duplicates("leg"); T["hits"] = [sum(z >= r.n for z in r.last10) for r in T.itertuples()]
N = T[((T.hits == 10) | (T.chance >= .9)) & ~T.skip].copy(); N["tier"] = ["No sweat" if r.chance >= .9 and r.hits == 10 else "Model 90%+, not 10 of 10" if r.chance >= .9 else "10 of 10, model under 90%" for r in N.itertuples()]; N = N.sort_values("chance", ascending=False)
R = [[r.leg, r.game, r.tier, r.hits, r.chance, FAIR(f"E{i}"), price(r), WORTH(f"G{i}", f"E{i}"), r.main, int(r.def_rank), txt(r.last10)] for i, r in enumerate(N.itertuples(), 2)]
ws = sheet("No sweat legs", ["Leg", "Game", "Group", "Hit in last 10", "Model's chance", "Fair price", "FanDuel's price (type it here)", "Worth it?", "Main FanDuel line", "Defense rank vs position (1 = softest of 32)", "Last 10, oldest to newest"], R, [40, 13, 27, 9, 10, 10, 15, 16, 10, 16, 44], {"Model's chance": "0%", "Fair price": OD, "FanDuel's price (type it here)": OD, "Main FanDuel line": "0.0"}, first=True, left=("Last 10, oldest to newest",))
for i in range(2, len(R) + 2): ws[f"G{i}"].fill = YEL
ws.conditional_formatting.add(f"H2:H{len(R)+1}", CellIsRule(operator="equal", formula=['"Better than fair"'], fill=GOOD)); ws.conditional_formatting.add(f"C2:C{len(R)+1}", CellIsRule(operator="equal", formula=['"No sweat"'], fill=GOOD))
# steady numbers sheet first so parlays can look chances up there
Q = T[~T.skip].sort_values(["game", "board_name", "prop", "n"]); R = [[r.leg, r.game, r.main, r.hits, r.chance, FAIR(f"E{i}"), int(r.def_rank), txt(r.last10)] for i, r in enumerate(Q.itertuples(), 2)]; last = len(R) + 1
PAR = json.load(open(sys.argv[4])); P = []
for i, p in enumerate(PAR, 2):
    assert all(l in set(Q.leg) for l in p["legs"]), p; l = p["legs"] + [None] * (4 - len(p["legs"])); look = "*".join(f"IF({c}{i}=\"\",1,INDEX('Steady numbers'!$E$2:$E${last},MATCH({c}{i},'Steady numbers'!$A$2:$A${last},0)))" for c in "BCDE"); P.append([p["name"], *l, "=" + look, FAIR(f"F{i}"), None, WORTH(f"H{i}", f"F{i}")])
if P:
    ws = sheet("Parlays", ["Parlay", "Leg 1", "Leg 2", "Leg 3", "Leg 4", "Chance all hit", "Fair price", "FanDuel's price (type it here)", "Worth it?"], P, [20, 34, 34, 34, 34, 11, 11, 15, 16], {"Chance all hit": "0%", "Fair price": OD, "FanDuel's price (type it here)": OD}, flt=False)
    for i in range(2, len(P) + 2): ws[f"H{i}"].fill = YEL
    ws.conditional_formatting.add(f"I2:I{len(P)+1}", CellIsRule(operator="equal", formula=['"Better than fair"'], fill=GOOD))
# all props against the last ten
H = ["Player", "Prop", "Model's side", "FanDuel line", "Model projects", "Hit in last 10", "Games counted", "Model's chance", "v0.7 check, same side", "FanDuel price", "Matchup for this pick", "Defense rank vs position (1 = softest of 32)", "Last 10 average"] + [f"{k} ago" if k > 1 else "Last game" for k in range(10, 0, -1)] + ["Card", "Game", "Team"]
X = x.assign(o=x.prop.map(ORD)).sort_values(["kickoff_utc", "team", "o", "model_probability"], ascending=[True, True, True, False]); R = []
for i, r in enumerate(X.itertuples(), 2):
    ov = r.pick != "UNDER"; g = f"N{i}:W{i}"; k = r.def_rank; mt = "" if pd.isna(k) else "Neutral" if 11 <= k <= 21 else "Helps" if (k <= 10) == ov else "Against"; od = r.yes_odds if r.pick == "YES" else r.over_odds if ov else r.under_odds; v7 = r.v07_probability_over if ov else 1 - r.v07_probability_over
    card = "Official" if r.official else "Raw bet" if r.status == "BET" else "Shadow" if r.status == "SHADOW_BET" else ""
    R.append([r.board_name, NAME[r.prop], r.pick.title(), r.line, r.model_point if r.prop != "sack_yes" else None, f'=COUNTIF({g},"{">" if ov else "<"}"&D{i})', f"=COUNT({g})", r.model_probability, None if pd.isna(v7) else v7, od, mt, None if pd.isna(k) else int(k), f"=AVERAGE({g})", *([None] * (10 - len(r.last10)) + list(r.last10)), card, r.game, r.team])
ws = sheet("Props and last 10", H, R, [23, 16, 9, 10, 10, 9, 9, 10, 12, 10, 12, 16, 10] + [7] * 10 + [10, 13, 7], {"FanDuel line": "0.0", "Model projects": "0.0", "Model's chance": "0%", "v0.7 check, same side": "0%", "FanDuel price": OD, "Last 10 average": "0.0"}); n = len(R) + 1
for a, c, b in (("F", ("greaterThanOrEqual", ["7"]), GOOD), ("F", ("between", ["0", "3"]), BAD), ("K", ("equal", ['"Helps"']), GOOD), ("K", ("equal", ['"Against"']), BAD), ("X", ("equal", ['"Official"']), GOOD)): ws.conditional_formatting.add(f"{a}2:{a}{n}", CellIsRule(operator=c[0], formula=c[1], fill=b))
if ALT is not None:
    A = ALT[ALT.chance.notna()].sort_values(["player_display_name", "prop", "n"]); R = [[f"{r.player_display_name} {int(r.n)}+ {NAME[r.prop].lower()}", r.main_line, r.over_odds, int(r.hits), int(r.games), r.chance, f"=IF(C{i}>0,100/(C{i}+100),-C{i}/(100-C{i}))", FAIR(f"F{i}"), f'=IF({r.n - .5}>B{i},"Above main line, untested",IF(F{i}>G{i},"Better than fair","Pass"))'] for i, r in enumerate(A.itertuples(), 2)]
    ws = sheet("Alternate lines", ["Leg", "Main FanDuel line", "FanDuel price", "Hit in last 10", "Games counted", "Our chance", "Chance needed to break even", "Fair price", "Verdict"], R, [40, 10, 10, 9, 9, 9, 13, 10, 26], {"Main FanDuel line": "0.0", "FanDuel price": OD, "Our chance": "0%", "Chance needed to break even": "0%", "Fair price": OD}); ws.conditional_formatting.add(f"I2:I{len(R)+1}", CellIsRule(operator="equal", formula=['"Better than fair"'], fill=GOOD))
R = [[r.leg, r.game, r.main, r.hits, r.chance, FAIR(f"E{i}"), int(r.def_rank), txt(r.last10)] for i, r in enumerate(Q.itertuples(), 2)]
sheet("Steady numbers", ["Number he keeps reaching", "Game", "Main FanDuel line", "Hit in last 10", "Model's chance", "Fair price", "Defense rank vs position (1 = softest of 32)", "Last 10, oldest to newest"], R, [40, 13, 10, 9, 10, 10, 16, 44], {"Main FanDuel line": "0.0", "Model's chance": "0%", "Fair price": OD}, left=("Last 10, oldest to newest",))
R = []
for s, grp in x.groupby("game", sort=False):
    a, h = grp.away_team.iloc[0].replace("LAR", "LA"), grp.home_team.iloc[0]
    for off, de in ((a, h), (h, a)):
        for g, st, lab in (("QB", "passing_yards", "QB passing yards"), ("QB", "passing_tds", "QB passing TDs"), ("QB", "rushing_yards", "QB rushing yards"), ("RB", "rushing_yards", "RB rushing yards"), ("RB", "receiving_yards", "RB receiving yards"), ("RB", "receptions", "RB receptions"), ("WR", "receiving_yards", "WR receiving yards"), ("WR", "receptions", "WR receptions"), ("TE", "receiving_yards", "TE receiving yards"), ("TE", "receptions", "TE receptions")):
            i = len(R) + 2; R.append([f"{off.replace('LA','LAR') if off == 'LA' else off} {lab}", "LAR" if de == "LA" else de, int(rank.loc[(de, g), st]), float(per.loc[(de, g), st]), float(avg.loc[g, st]), f"=D{i}/E{i}-1", s])
ws = sheet("Matchups", ["Offense and stat", "Facing", "Defense rank (1 = softest of 32)", "Allowed per game", "League average", "Vs average", "Game"], R, [28, 9, 15, 11, 11, 10, 13], {"Allowed per game": "0.0", "League average": "0.0", "Vs average": "+0%;-0%;0%"}); n = len(R) + 1
ws.conditional_formatting.add(f"C2:C{n}", CellIsRule(operator="between", formula=["1", "10"], fill=GOOD)); ws.conditional_formatting.add(f"C2:C{n}", CellIsRule(operator="between", formula=["22", "32"], fill=BAD))
G = []
for s in dict.fromkeys(x.slate):
    g = pd.read_csv(f"predictions/locked/{s}_game_shadow.csv").iloc[0]; a = g.away_team.replace("LAR", "LA").replace("LA", "LAR"); G.append([f"{a} @ {g.home_team}", g.model_away_points, g.model_home_points, g.spread_pick.replace("LA ", "LAR "), g.spread_probability, g.ml_pick.replace("LAR", "LA").replace("LA", "LAR"), g.ml_probability, g.total_pick.title(), g.total_probability, "; ".join(k for k, v in (("Spread", g.spread_status), ("Moneyline", g.ml_status), ("Total", g.total_status)) if v == "BET") or "none"])
sheet("Game picks", ["Game", "Model away score", "Model home score", "Spread lean", "Chance", "Winner lean", "Chance ", "Total lean", "Chance  ", "Shadow bets"], G, [15, 11, 11, 13, 9, 11, 9, 13, 9, 20], {"Model away score": "0.0", "Model home score": "0.0", "Chance": "0%", "Chance ": "0%", "Chance  ": "0%"}, flt=False)
K = [("What to edit", "Only the yellow boxes: type FanDuel's price (for example -450) and the next column says if it beats the fair price."), ("Last 10", "The last 10 games he played this season, through Week 15. Oldest first. A game with offensive snaps and no stats counts as 0. Players with fewer games show what they have."),
     ("No sweat", "He reached the number in 10 of his last 10 and the model gives it 90% or better. In 2024-2026, 547 legs like that hit 94%. That count includes 12 QB rushing legs, which went 8-4 and are left out here."), ("Model 90%+, not 10 of 10", "He missed it once or twice in 10, but the model still gives 90% or better. Numbers hit 9 or 10 times with a 90% model chance went about 90% on the 9-of-10 group (372 legs)."),
     ("10 of 10, model under 90%", "In 2024-2026 these hit 90% when the model said 85-90%, 84% at 80-85% and 76% at 70-80%."), ("Fair price", "The price where the bet breaks even if the model is right. Only a better price is worth a look. These lower numbers are not FanDuel quotes, and FanDuel may not offer each one."),
     ("Parlay chance", "The legs' chances multiplied. In past weeks, two legs from the same game both hit 87-89% of the time, about what multiplying gives."), ("Model's chance", "Props tab: the locked card's number (v0.3, or the add-on for receptions and TE yards). v0.7 check: the newer shadow model on the same side. Legs start from FanDuel's main line and price and use our models only for how results spread around it (QB passing legs use v0.3 alone)."),
     ("Defense rank", "What each defense has allowed per game this season to QBs, RBs, WRs or TEs. 1 gives up the most, 32 the least."), ("Left out of legs", "Matthew Stafford (known Rams data problem in v0.3), QB rushing yards (failed the test) and players with fewer than 10 games."),
     ("Status", "Tracking only. No sweat legs are a separate list and do not count on the Official, Top 10 or Raw cards. Locked picks are unchanged.")]
if ALT is not None: K[0] = ("Prices", "FanDuel prices come from your screenshots. \"Not offered\" means the number was not on them. You can type a new price over any price cell."); K.insert(6, ("Alternate lines", "Our chance starts from FanDuel's main line and price. It was only tested on numbers below the main line, so anything above it is marked untested and is not a pick."))
if not P: K = [q for q in K if q[0] != "Parlay chance"]
ws = sheet("How to read", ["Topic", "What it means"], [list(k) for k in K], [27, 115], freeze="A2", left=("What it means",), flt=False)
for row in ws.iter_rows(min_row=2):
    row[0].font = Font(name="Arial", size=10, bold=True)
    for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
W.save(sys.argv[2]); N[["season", "week", "game", "team", "player_id", "board_name", "prop", "n", "hits", "chance", "tier", "main", "def_rank", "leg"]].to_csv(sys.argv[3], index=False); print(N[["leg", "hits", "chance", "tier", "def_rank"]].round(3).to_string(index=False))

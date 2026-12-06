"""How players' outcomes move together, against the model's own (independent) projections.

    python -m research.pbp_corr

For every pair of skaters in a game (teammates and opponents), the joint hit rate of two props
(both 1+ point, both 1+ goal, ...) is compared with the product of the model's marginal
probabilities. lift = actual joint rate / mean(pA * pB). lift 1.00 = independence is right.

Pairs are grouped by how they were deployed: same forward line / D pair / PP unit (the night's
actual lines, i.e. what a line chart gives you) and by the 5v5 seconds they actually shared
(research/_cache/pbp/pairs_*.parquet). Marginals come from data/backtest/backtest_tonight.parquet
(walk-forward, fitted on earlier seasons only, lines known).

Out-of-sample check: lifts are fitted on 2022-23 + 2023-24 and scored on 2024-25 by log loss of
the joint event (independent product vs product x lift).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C

PBP = Path(__file__).parent / "_cache" / "pbp"
YEARS = (2023, 2024, 2025)
pd.set_option("display.width", 200)


def load():
    b = pd.read_parquet(C.DATA / "backtest" / "backtest_tonight.parquet")
    b = b[b.game_type == 2].copy()
    sg = pd.concat([pd.read_parquet(C.LAKE / f"skater_games_{y}.parquet",
                                    columns=["game_id", "player", "toi_5v5", "toi_pp", "ppg", "goals"]) for y in YEARS])
    b = b.merge(sg.drop(columns="goals"), on=["game_id", "player"], how="left")
    b["y_pt"], b["y_g"], b["y_a"] = (b.points > 0), (b.goals > 0), (b.assists > 0)
    b["y_s2"], b["y_s3"], b["y_pp"] = (b.sog >= 2), (b.sog >= 3), (b.ppp > 0)
    b["p_pt"], b["p_g"], b["p_a"] = b.p_pts_1, b.p_g_1, b.p_a_1
    b["p_s2"], b["p_s3"], b["p_pp"] = b.p_sog_2, b.p_sog_3, b.p_ppp_1
    return b


def shared_goals(years) -> pd.DataFrame:
    """Per teammate pair-game: number of goals both were credited on (scorer / A1 / A2)."""
    rows = []
    for y in years:
        s = pd.read_parquet(C.LAKE / f"shots_{y}.parquet", columns=["game_id", "event", "shooter", "a1", "a2", "strength"])
        s = s[s.event == "goal"]
        for gid, sh, a1, a2, st in zip(s.game_id, s.shooter, s.a1, s.a2, s.strength.astype(str)):
            ids = [int(x) for x in (sh, a1, a2) if pd.notna(x)]
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j:
                        rows.append((gid, ids[i], ids[j], st == "pp"))
    g = pd.DataFrame(rows, columns=["game_id", "player", "other", "pp"])
    return g.groupby(["game_id", "player", "other"]).agg(shared_g=("pp", "size"), shared_ppg=("pp", "sum")).reset_index()


def pairs(b: pd.DataFrame) -> pd.DataFrame:
    cols = ["game_id", "season", "team", "player", "grp", "line", "pp_unit", "toi_5v5", "toi_pp",
            "y_pt", "y_g", "y_a", "y_s2", "y_s3", "y_pp", "p_pt", "p_g", "p_a", "p_s2", "p_s3", "p_pp"]
    x = b[cols]
    m = x.merge(x, on=["game_id", "season"], suffixes=("_a", "_b"))
    m = m[m.player_a < m.player_b]
    m["mate"] = m.team_a == m.team_b
    ov = pd.concat([pd.read_parquet(PBP / f"pairs_{y}.parquet") for y in YEARS]).drop(columns="same_team")
    m = m.merge(ov.rename(columns={"player": "player_a", "other": "player_b"}), on=["game_id", "player_a", "player_b"], how="left")
    m["secs"] = m.secs.fillna(0)
    # share of the pair's 5v5 time spent together: shared / the smaller of their 5v5 TOIs
    m["ov"] = m.secs / np.maximum(np.minimum(m.toi_5v5_a, m.toi_5v5_b), 60)
    return m


def category(m: pd.DataFrame) -> pd.Series:
    ff = (m.grp_a == "F") & (m.grp_b == "F")
    dd = (m.grp_a == "D") & (m.grp_b == "D")
    same_line = m.line_a == m.line_b
    same_pp = (m.pp_unit_a == m.pp_unit_b) & (m.pp_unit_a > 0)
    c = np.select(
        [m.mate & ff & same_line, m.mate & dd & same_line, m.mate & ~ff & ~dd & (m.ov >= 0.5),
         m.mate & same_pp, m.mate,
         ~m.mate & (m.ov >= 0.4), ~m.mate],
        ["T: same F line", "T: same D pair", "T: F + D (50%+ of 5v5 together)",
         "T: same PP unit only", "T: other teammates",
         "O: direct matchup (40%+ 5v5 vs)", "O: other opponents"], "?")
    return pd.Series(c, index=m.index)


PROPS = [("pt", "pt", "1+ pt / 1+ pt"), ("g", "g", "1+ G / 1+ G"), ("g", "pt", "1+ G (A) / 1+ pt (B)"),
         ("a", "a", "1+ A / 1+ A"), ("s2", "s2", "2+ SOG / 2+ SOG"), ("s3", "s3", "3+ SOG / 3+ SOG"),
         ("pp", "pp", "1+ PPP / 1+ PPP")]


def lift_table(m: pd.DataFrame, by) -> pd.DataFrame:
    out = {}
    for a, bb, lab in PROPS:
        j = (m[f"y_{a}_a"] & m[f"y_{bb}_b"]).astype(float)
        p = m[f"p_{a}_a"] * m[f"p_{bb}_b"]
        g = pd.DataFrame({"j": j, "p": p, "k": by}).groupby("k")
        out[lab] = g.j.mean() / g.p.mean()
    t = pd.DataFrame(out)
    t.insert(0, "pairs", by.value_counts())
    return t


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    b = load()
    m = pairs(b)
    m = m.copy()
    m["cat"] = category(m)
    print(f"{len(b):,} skater-games, {len(m):,} pairs, {m.game_id.nunique():,} games\n")

    # marginal calibration first: lifts are only meaningful if the marginals are right
    cal = pd.DataFrame({k: [b[f"y_{k}"].mean(), b[f"p_{k}"].mean()] for k in ("pt", "g", "a", "s2", "s3", "pp")},
                       index=["actual", "model"]).T
    print("marginal calibration (regular season 2023-25):\n", cal.round(4), "\n")

    print("LIFT = actual joint hit rate / model's independent product, by deployment (pairs counted once)")
    print("(G/pt is ordered: A scores, B gets a point; computed on both orders)")
    t = lift_table(m, m.cat)
    mo = m.rename(columns=lambda c: c.replace("_a", "_X").replace("_b", "_a").replace("_X", "_b"))
    both = pd.concat([m, mo])
    j = (both.y_g_a & both.y_pt_b).astype(float)
    p = both.p_g_a * both.p_pt_b
    g = pd.DataFrame({"j": j, "p": p, "k": both.cat}).groupby("k")
    t["1+ G (A) / 1+ pt (B)"] = g.j.mean() / g.p.mean()
    print(t.round(2).to_string(), "\n")

    # by line slot for forward linemates: is top-line correlation bigger?
    ff = m[m.cat == "T: same F line"]
    print("same F line, by line number:")
    print(lift_table(ff, ff.line_a.astype(int).rename("line")).round(2).to_string(), "\n")

    # continuous overlap: teammates by share of 5v5 together, split by PP unit
    tm = m[m.mate].copy()
    same_pp = (tm.pp_unit_a == tm.pp_unit_b) & (tm.pp_unit_a > 0)
    k = pd.cut(tm.ov, [-0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 2], labels=["<5%", "5-20%", "20-40%", "40-60%", "60-80%", "80%+"])
    print("teammates by share of 5v5 time together x same PP unit (1+ pt / 1+ pt lift):")
    j = (tm.y_pt_a & tm.y_pt_b).astype(float)
    p = tm.p_pt_a * tm.p_pt_b
    g = pd.DataFrame({"j": j, "p": p, "ov": k, "pp": same_pp.map({True: "same PP unit", False: "not"})})
    print(g.groupby(["ov", "pp"], observed=True).apply(lambda d: pd.Series(
        {"pairs": len(d), "lift": d.j.mean() / d.p.mean()})).unstack().round(2).to_string(), "\n")

    # mechanism: how much of the teammate point correlation is the SAME goal?
    sgl = shared_goals(YEARS)
    tm = tm.merge(sgl.rename(columns={"player": "player_a", "other": "player_b"}), on=["game_id", "player_a", "player_b"], how="left")
    tm["shared_g"] = tm.shared_g.fillna(0)
    print("teammates with both 1+ pt: share of those games where they were on the same goal")
    hit = tm[tm.y_pt_a & tm.y_pt_b]
    jp = (tm.y_pt_a & tm.y_pt_b).astype(float)
    excess = tm.groupby("cat").apply(lambda d: pd.Series({
        "both-pt games": int((d.y_pt_a & d.y_pt_b).sum()),
        "same goal": (d.shared_g[d.y_pt_a & d.y_pt_b] > 0).mean(),
        "lift": (d.y_pt_a & d.y_pt_b).mean() / (d.p_pt_a * d.p_pt_b).mean(),
        "lift w/o shared-goal games": ((d.y_pt_a & d.y_pt_b) & (d.shared_g == 0)).mean() / (d.p_pt_a * d.p_pt_b).mean(),
    }))
    print(excess.round(3).to_string(), "\n")

    # out of sample: fit category lifts on 2023-24, score 2025
    print("out-of-sample (lifts fitted 2023+2024, scored 2025): log loss of the joint event, x1000")
    tr, te = m[m.season < 2025], m[m.season == 2025]
    res = []
    for a, bb, lab in PROPS:
        if a != bb:
            continue
        jt = (tr[f"y_{a}_a"] & tr[f"y_{bb}_b"]).astype(float)
        pt_ = tr[f"p_{a}_a"] * tr[f"p_{bb}_b"]
        lifts = (pd.DataFrame({"j": jt, "p": pt_, "k": tr.cat}).groupby("k").sum().pipe(lambda d: d.j / d.p))
        y = (te[f"y_{a}_a"] & te[f"y_{bb}_b"]).astype(float).to_numpy()
        p0 = (te[f"p_{a}_a"] * te[f"p_{bb}_b"]).to_numpy()
        p1 = np.minimum(p0 * te.cat.map(lifts).to_numpy(), np.minimum(te[f"p_{a}_a"], te[f"p_{bb}_b"]).to_numpy())
        for cat in ["T: same F line", "T: same D pair", "T: F + D (50%+ of 5v5 together)", "T: same PP unit only", "O: direct matchup (40%+ 5v5 vs)"]:
            s = (te.cat == cat).to_numpy()
            res.append({"prop": lab, "group": cat, "pairs": int(s.sum()), "2025 lift": y[s].mean() / p0[s].mean(),
                        "fitted lift": lifts.get(cat), "LL indep": 1000 * logloss(y[s], p0[s]),
                        "LL w/ lift": 1000 * logloss(y[s], p1[s])})
    r = pd.DataFrame(res)
    r["gain %"] = 100 * (r["LL indep"] - r["LL w/ lift"]) / r["LL indep"]
    print(r.round(3).to_string(index=False))
    m.to_parquet(PBP / "corr_pairs.parquet", index=False)


if __name__ == "__main__":
    main()

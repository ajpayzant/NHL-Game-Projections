"""Opponent-matchup features for the study (all pregame): python -m research.pbp_opp_feat
-> research/_cache/pbp/opp_ratings.parquet, opp_qoc.parquet, opp_match.parquet

ratings   each skater's 5v5-ish (EV) on-ice shots / xG / goals against per minute and on-ice xGF%,
          EW sums over earlier games (half-life 40 games), shrunk toward the league
qoc       per skater-game: the 5v5-seconds-weighted ratings of the opponents and teammates he
          faced that night, then his EW history of those (half-life 40 games): quality of
          competition / teammates entering each game
match     league line matching: the share of a skater's 5v5 seconds spent against each opposing
          slot (F1-F4, D1-D3), by his own slot and home / away, per season (from actual lines)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

OUT = Path(__file__).parent / "_cache" / "pbp"
HL = 40
K_MIN = 300      # minutes of league-average exposure in the shrinkage


def ew_sum(df: pd.DataFrame, by: str, cols: list[str], hl: float) -> pd.DataFrame:
    """EW sums of earlier rows only (shifted), per group, in row order."""
    g = df.groupby(by, sort=False)
    return pd.DataFrame({c: g[c].transform(lambda s: s.shift(1).ewm(halflife=hl).sum()) for c in cols}, index=df.index)


def main():
    pg = pd.read_parquet(C.LAKE / "player_games.parquet",
                         columns=["game_id", "date", "season", "game_type", "team", "opp", "is_home", "player", "pos", "line",
                                  "toi_ev", "osa_ev", "osf_ev", "oxga_ev", "oxgf_ev", "oga_ev", "ogf_ev"])
    pg = pg[pg.toi_ev.notna() & (pg.toi_ev > 0)].copy()
    pg["date"] = pd.to_datetime(pg.date)
    pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
    pg["mins"] = pg.toi_ev / 60
    pg["grp"] = np.where(pg.pos.astype(str) == "D", "D", "F")
    tot = pg[["mins", "osa_ev", "oxga_ev", "oga_ev", "osf_ev", "oxgf_ev"]].sum()
    L = {c: tot[c] / tot["mins"] for c in ("osa_ev", "oxga_ev", "oga_ev", "osf_ev", "oxgf_ev")}
    e = ew_sum(pg, "player", ["mins", "osa_ev", "oxga_ev", "oga_ev", "osf_ev", "oxgf_ev"], HL)
    r = pd.DataFrame({"game_id": pg.game_id, "player": pg.player})
    for c, nm in (("osa_ev", "sa"), ("oxga_ev", "xga"), ("oga_ev", "ga"), ("osf_ev", "sf"), ("oxgf_ev", "xgf")):
        k = K_MIN * (2 if c in ("oga_ev",) else 1)
        r[f"rel_{nm}"] = ((e[c].fillna(0) + k * L[c]) / (e["mins"].fillna(0) + k)) / L[c]
    xf, xa = e.oxgf_ev.fillna(0), e.oxga_ev.fillna(0)
    r["xgf_pct"] = (xf + 10) / (xf + xa + 20)
    r.to_parquet(OUT / "opp_ratings.parquet", index=False)
    print("ratings", len(r), flush=True)

    # quality of competition / teammates per game, then the EW history
    pairs = pd.concat([pd.read_parquet(OUT / f"pairs_{y}.parquet") for y in range(2018, C.CURRENT_SEASON + 1)], ignore_index=True)
    rat = r.rename(columns={"player": "other"})
    pr = pairs.merge(rat, on=["game_id", "other"], how="inner")
    rows = {}
    for same, tag in ((False, "qoc"), (True, "qot")):
        x = pr[pr.same_team == same]
        w = x.secs.astype(float)
        agg = pd.DataFrame({"game_id": x.game_id, "player": x.player, "w": w,
                            **{f"{tag}_{c}": x[c] * w for c in ("xgf_pct", "rel_xgf", "rel_xga", "rel_sa")}})
        s = agg.groupby(["game_id", "player"]).sum()
        for c in ("xgf_pct", "rel_xgf", "rel_xga", "rel_sa"):
            s[f"{tag}_{c}"] /= s.w
        rows[tag] = s.rename(columns={"w": f"{tag}_w"})
    q = pg[["game_id", "player", "date"]].join(rows["qoc"], on=["game_id", "player"]).join(rows["qot"], on=["game_id", "player"])
    q = q.sort_values(["date", "game_id"]).reset_index(drop=True)
    cols = [c for c in q.columns if c.startswith(("qoc_", "qot_")) and not c.endswith("_w")]
    num = q[cols].mul(q.qoc_w.fillna(0), axis=0).fillna(0)   # weight a game by its 5v5 seconds
    num["w"] = q.qoc_w.fillna(0)
    num["player"] = q.player
    e2 = ew_sum(num, "player", cols + ["w"], HL)
    out = pd.DataFrame({"game_id": q.game_id, "player": q.player})
    lg = {c: (q[c] * q.qoc_w).sum() / q.qoc_w[q[c].notna()].sum() for c in cols}
    for c in cols:   # shrink toward the league average with 3,000 seconds (~60 5v5 minutes)
        out[f"{c}_hist"] = (e2[c] + 3000 * lg[c]) / (e2["w"] + 3000)
    out.to_parquet(OUT / "opp_qoc.parquet", index=False)
    print("qoc", len(out), flush=True)

    # league line matching from actual lines
    lab = pg[["game_id", "player", "grp", "line", "is_home", "season"]].dropna(subset=["line"])
    lab["slot"] = lab.grp + lab.line.astype(int).astype(str)
    opp = pairs[~pairs.same_team]
    m = opp.merge(lab[["game_id", "player", "slot", "is_home", "season"]], on=["game_id", "player"]) \
           .merge(lab[["game_id", "player", "slot"]].rename(columns={"player": "other", "slot": "oslot"}), on=["game_id", "other"])
    m["tot"] = m.groupby(["game_id", "player"]).secs.transform("sum")
    m["share"] = m.secs / m.tot
    mt = m.groupby(["season", "slot", "is_home", "oslot"]).share.sum() / m.groupby(["season", "slot", "is_home"]).apply(
        lambda x: x[["game_id", "player"]].drop_duplicates().shape[0])
    mt = mt.rename("share").reset_index()
    mt.to_parquet(OUT / "opp_match.parquet", index=False)
    print("match", len(mt), flush=True)


if __name__ == "__main__":
    main()

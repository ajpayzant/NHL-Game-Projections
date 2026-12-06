"""Pregame features for hits / blocks / faceoffs (research only).

    python -m research.hbf_features      -> research/_cache/hbf/ft.parquet

Every rate is an EW sum over the key's EARLIER games (ew.pregame), so nothing leaks.
Player:  hits / blocks / faceoffs taken per second by strength, blocks per on-ice attempt against,
         on-ice attempts against per second, faceoff wins / draws.
Team:    attempts for / against per 60, hits taken per game, share of own attempts that get
         blocked, faceoffs per game, team FO%, rink scorer factor for hits and blocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ew
import parse
from research.hbf_common import H, YEARS, skaters, teams

GAP = 20
ST = ("ev", "pp", "sh")


def on_ice_against() -> pd.DataFrame:
    """Shot attempts (incl. blocked, excl. teammate-blocked can't be told apart here) against
    each skater while he was on the ice, by HIS strength."""
    out = []
    flip = {"ev": "ev", "pp": "sh", "sh": "pp"}
    for y in YEARS:
        s = parse.load("shots", [y])
        s = s[["game_id", "strength", "event"] + [f"op{i}" for i in range(1, 7)]]
        s = s.assign(st=s.strength.astype(str).map(flip))
        long = s.melt(id_vars=["game_id", "st"], value_vars=[f"op{i}" for i in range(1, 7)], value_name="player").dropna(subset=["player"])
        g = long.groupby(["game_id", "player", "st"]).size().unstack(fill_value=0)
        g.columns = [f"ca_on_{c}" for c in g.columns]
        out.append(g.reset_index())
    d = pd.concat(out, ignore_index=True).fillna(0)
    d["player"] = d.player.astype("int64")
    return d


def league_ref(t: pd.DataFrame, cols: list[str], hl: float = 400) -> pd.DataFrame:
    """EW league per-team-game mean of `cols` from earlier team-games (date order)."""
    x = t[["date", "season"] + cols].copy()
    x["k"] = 0
    x["one"] = 1.0
    e = ew.pregame(x, "k", cols + ["one"], hl)
    return e[cols].div(e["one"].replace(0, np.nan), axis=0)


def build() -> pd.DataFrame:
    sg = skaters()
    ca = on_ice_against()
    sg = sg.merge(ca, on=["game_id", "player"], how="left")
    have_ca = sg.game_id.isin(ca.game_id.unique())
    for s in ST:
        c = f"ca_on_{s}"
        sg[c] = np.where(have_ca, sg.get(c, 0).fillna(0), np.nan)
    for c in ("hits_pp", "hits_sh", "hits_ev", "blk_pp", "blk_sh", "blk_ev"):
        if c not in sg:
            sg[c] = 0
    # on-ice data needs shifts; blocks-per-attempt only where ca exists
    sg["blk_ev_ca"] = np.where(have_ca, sg.blk_ev, np.nan)
    sg["blk_sh_ca"] = np.where(have_ca, sg.blk_sh, np.nan)
    sg["toi_ev_ca"] = np.where(have_ca, sg.toi_ev, np.nan)
    sg["toi_sh_ca"] = np.where(have_ca, sg.toi_sh, np.nan)

    # ----- player EW sums at several half-lives
    pcols = ["toi_ev", "toi_pp", "toi_sh", "hits_ev", "hits_pp", "hits_sh", "blk_ev", "blk_pp", "blk_sh",
             "fo_ev", "fo_pp", "fo_sh", "fo_w", "fo", "ca_on_ev", "ca_on_sh", "blk_ev_ca", "blk_sh_ca",
             "toi_ev_ca", "toi_sh_ca"]
    for hl in (5, 10, 20, 40, 80, 160):
        e = ew.pregame(sg, "player", pcols, hl, GAP)
        sg[[f"p{hl}_{c}" for c in pcols]] = e.to_numpy()
    sg["gp_prev"] = sg.groupby("player").cumcount()

    # ----- team table
    t = teams()
    t["gp1"] = 1.0
    t["att_for_blk"] = t.opp_blk  # own attempts blocked by the opponent
    t["game_hits"] = t.hits + t.opp_hits
    t["game_blk"] = t.blk + t.opp_blk
    tcols = ["att_for", "att_ag", "hits", "hits_tkn", "blk", "att_for_blk", "fo", "fo_w", "gp1", "pp_secs", "sh_secs"]
    e = ew.pregame(t, "team", tcols, 20, 10)
    for c in tcols:
        t[f"t_{c}"] = e[c].to_numpy()
    ref = league_ref(t, ["att_for", "hits", "blk", "fo", "att_for_blk"])
    for c in ref:
        t[f"lg_{c}"] = ref[c].to_numpy()

    # rink factor: this rink's home games vs the same team's road games (long memory)
    home = t[t.is_home].copy(); road = t[~t.is_home].copy()
    for df in (home, road):
        df["one"] = 1.0
    eh = ew.pregame(home, "team", ["game_hits", "game_blk", "one"], 82, 20)
    er = ew.pregame(road, "team", ["game_hits", "game_blk", "one"], 82, 20)
    home[["h_hits", "h_blk", "h_n"]] = eh.to_numpy()
    road[["r_hits", "r_blk", "r_n"]] = er.to_numpy()
    # carry the latest road state onto each home game (as-of merge on date)
    hh = home[["game_id", "team", "date", "h_hits", "h_blk", "h_n", "game_hits", "game_blk"]].sort_values("date")
    rr = road[["team", "date", "r_hits", "r_blk", "r_n", "game_hits", "game_blk"]].rename(
        columns={"game_hits": "rg_hits", "game_blk": "rg_blk"}).sort_values("date")
    # road state INCLUDING that road game, as of strictly earlier dates
    rr["r_hits"] += rr.rg_hits; rr["r_blk"] += rr.rg_blk; rr["r_n"] += 1
    hh["dt"] = pd.to_datetime(hh.date); rr["dt"] = pd.to_datetime(rr.date)
    m = pd.merge_asof(hh.sort_values("dt"), rr.drop(columns="date").sort_values("dt"), on="dt", by="team",
                      allow_exact_matches=False)
    K = 15.0
    for c in ("hits", "blk"):
        road_mean = m[f"r_{c}"] / m.r_n
        m[f"rink_{c}"] = np.log(((m[f"h_{c}"] + K * road_mean) / (m.h_n + K)) / road_mean)
    rink = m[["game_id", "rink_hits", "rink_blk"]]
    t = t.merge(rink, on="game_id", how="left")

    tf = t[["game_id", "team", "opp", "is_home", "t_gp1", "t_att_for", "t_att_ag", "t_hits", "t_hits_tkn", "t_blk",
            "t_att_for_blk", "t_fo", "t_fo_w", "t_pp_secs", "t_sh_secs",
            "lg_att_for", "lg_hits", "lg_blk", "lg_fo", "lg_att_for_blk", "rink_hits", "rink_blk",
            "fo", "fo_w", "hits", "blk", "att_ag"]].rename(columns={"fo": "team_fo", "fo_w": "team_fo_w", "hits": "team_hits",
                                                                  "blk": "team_blk", "att_ag": "team_att_ag"})
    opp = tf[["game_id", "team", "t_gp1", "t_att_for", "t_hits_tkn", "t_att_for_blk", "t_fo", "t_fo_w", "t_pp_secs", "t_sh_secs"]].rename(
        columns=lambda c: "o_" + c[2:] if c.startswith("t_") else ("opp" if c == "team" else c))
    tf = tf.merge(opp, on=["game_id", "opp"])
    sg = sg.merge(tf.drop(columns=["opp", "is_home"]), on=["game_id", "team"], how="left")
    H.mkdir(parents=True, exist_ok=True)
    sg.to_parquet(H / "ft.parquet", index=False)
    tf.to_parquet(H / "team_ft.parquet", index=False)
    return sg


if __name__ == "__main__":
    d = build()
    print(d.shape)
    print(d[["rink_hits", "rink_blk"]].describe())

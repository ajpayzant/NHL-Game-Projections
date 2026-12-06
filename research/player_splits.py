"""One skater's SOG and shot attempts split by game state and by who he was on the ice with.

    python research/player_splits.py "Jack Hughes"            # current season
    python research/player_splits.py 8481559 --season 2026 --min-5v5 10 --min-pp 3

Ice time comes from the shift chart second by second; each of the player's attempts is
credited to the state and teammates on the ice for the second the event is credited to
(the same rule parse.OnIce uses). Shots and TOI therefore come from the same source, so
per-60 rates are consistent. Games without a shift chart only appear in the game log and
the official-strength totals.

Writes data/splits/<name>_<season>.xlsx and prints the headline tables.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import fetch  # noqa: E402
import parse  # noqa: E402

OUT = C.DATA / "splits"


def state_label(f: int, a: int, own_g: bool, opp_g: bool) -> str:
    """Detailed state from the player's side: skaters for v skaters against."""
    if not own_g:
        return f"EN pulled {f}v{a}"
    if not opp_g:
        return f"vs EN {f}v{a}"
    return f"{f}v{a}"


def bucket(f: int, a: int, own_g: bool, opp_g: bool) -> str:
    if not own_g or not opp_g:
        return "Empty net"
    if f == a == 5:
        return "5v5"
    if f > a:
        return "PP"
    if f < a:
        return "SH"
    return "4v4/3v3"


def _str(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def game_seconds(year: int, gid: int, pid: int):
    """Per-second rows of the player's ice time: (bucket, detail, teammates on)."""
    pbp = fetch.read_raw(year, gid, "pbp")
    try:
        shifts = fetch.read_raw(year, gid, "shifts")["data"]
    except FileNotFoundError:
        return None
    if not shifts:
        return None
    offsets = parse._period_offsets(pbp)
    ice = parse.OnIce(shifts, offsets)
    if pid not in ice.idx:
        return None
    goalies = {r["playerId"] for r in pbp["rosterSpots"] if r.get("positionCode") == "G"}
    my_team = ice.team[pid]
    team = np.array([ice.team[q] for q in ice.players])
    is_g = np.array([q in goalies for q in ice.players])
    mine, theirs = (team == my_team), (team != my_team)
    n_for = ice.m[mine & ~is_g].sum(0)
    n_ag = ice.m[theirs & ~is_g].sum(0)
    g_for = ice.m[mine & is_g].any(0)
    g_ag = ice.m[theirs & is_g].any(0)
    me = ice.m[ice.idx[pid]]
    mates_idx = np.flatnonzero(mine & ~is_g & (np.arange(len(ice.players)) != ice.idx[pid]))
    mates_ids = [ice.players[j] for j in mates_idx]
    sub = ice.m[mates_idx]

    def state_at(sec: int):
        return int(n_for[sec]), int(n_ag[sec]), bool(g_for[sec]), bool(g_ag[sec])

    rows = []
    for sec in np.flatnonzero(me):
        f, a, og, pg = state_at(sec)
        on = tuple(mates_ids[k] for k in np.flatnonzero(sub[:, sec]))
        rows.append((bucket(f, a, og, pg), state_label(f, a, og, pg), on))

    def credited(t: int, period: int):
        start = offsets[period]
        sec = min(t - 1 if t > start else t, ice.n - 1)
        f, a, og, pg = state_at(sec)
        on = tuple(mates_ids[k] for k in np.flatnonzero(sub[:, sec]))
        return bucket(f, a, og, pg), state_label(f, a, og, pg), on, bool(me[sec])

    return rows, credited


def per60(x, secs):
    return np.where(secs > 0, x / np.maximum(secs, 1) * 3600, np.nan)


def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """df: one row per second (secs=1) or per shot (sog/att flags)."""
    g = df.groupby(keys, dropna=False).agg(secs=("secs", "sum"), sog=("sog", "sum"), att=("att", "sum"),
                                           goals=("goal", "sum"), gp=("game_id", "nunique")).reset_index()
    g["TOI"] = (g.secs / 60).round(1)
    g["SOG/60"] = per60(g.sog, g.secs).round(1)
    g["Att/60"] = per60(g.att, g.secs).round(1)
    g["SOG/Att"] = (g.sog / g.att.replace(0, np.nan)).round(3)
    return g.rename(columns={"sog": "SOG", "att": "Att", "goals": "G", "gp": "GP"}).drop(columns="secs")


def season_label(s: int) -> str:
    return f"{s}-{(s + 1) % 100:02d}"


def with_seasons(frame: pd.DataFrame, key: str, seasons: list[int]) -> pd.DataFrame:
    """Pooled summary by key, plus TOI / SOG/60 / Att/60 for each season side by side."""
    out = summarise(frame, [key])
    if len(seasons) > 1:
        for s in seasons:
            p = summarise(frame[frame.season == s], [key])[[key, "TOI", "SOG/60", "Att/60"]]
            p.columns = [key] + [f"{c} {season_label(s)}" for c in ("TOI", "SOG/60", "Att/60")]
            out = out.merge(p, on=key, how="left")
    return out


def _rates(d: pd.DataFrame) -> dict:
    secs = d.secs.sum()
    sog, att = int(d.sog.sum()), int(d.att.sum())
    return {"TOI": round(secs / 60, 1), "SOG": sog, "Att": att, "G": int(d.goal.sum()),
            "SOG/60": round(sog / secs * 3600, 1) if secs else np.nan,
            "Att/60": round(att / secs * 3600, 1) if secs else np.nan,
            "SOG/Att": round(sog / att, 3) if att else np.nan}


def key_tables(X: pd.DataFrame, focus: list[int], names: dict, pos: dict, seasons: list[int],
               min_pair: float = 5.0) -> dict[str, pd.DataFrame]:
    """Tables built around a short list of teammates."""
    nm = lambda q: f"{names.get(q, q)} ({pos.get(q, '?')})"  # noqa: E731

    def ini(q):  # J.Bratt, L.Hughes
        n = str(names.get(q, q)).split(" ", 1)
        return f"{n[0][0]}.{n[1]}" if len(n) > 1 else n[0]
    periods = [("Both", X)] + ([(season_label(s), X[X.season == s]) for s in seasons] if len(seasons) > 1 else [])
    has = {q: X.mates.map(lambda m, q=q: q in m) for q in focus}

    # 1. each key mate: his SOG/Att with that mate on, by strength and season (long)
    long = []
    for q in focus:
        for strength in ("All", "5v5", "PP"):
            for per, fr in periods:
                fr = fr if strength == "All" else fr[fr.bucket == strength]
                w = has[q].loc[fr.index]
                long.append({"Teammate": nm(q), "Strength": strength, "Season": per, **_rates(fr[w])})
    by_mate = pd.DataFrame(long)

    # 2. with vs without, 5v5 and PP, by season
    ww = []
    for q in focus:
        for strength in ("5v5", "PP"):
            for per, fr in periods:
                fr = fr[fr.bucket == strength]
                w = has[q].loc[fr.index]
                a, b = _rates(fr[w]), _rates(fr[~w])
                ww.append({"Teammate": nm(q), "Strength": strength, "Season": per,
                           "TOI with": a["TOI"], "SOG/60 with": a["SOG/60"], "Att/60 with": a["Att/60"],
                           "TOI w/o": b["TOI"], "SOG/60 w/o": b["SOG/60"], "Att/60 w/o": b["Att/60"],
                           "SOG/60 diff": round(a["SOG/60"] - b["SOG/60"], 1)
                           if a["TOI"] and b["TOI"] else np.nan})
    with_wo = pd.DataFrame(ww)

    # 3. pairs of key mates on together with him (whoever else is out there)
    pairs = []
    for strength in ("5v5", "PP"):
        for i, a in enumerate(focus):
            for b in focus[i + 1:]:
                row = {"Strength": strength, "Pair": f"{ini(a)} + {ini(b)}"}
                for per, fr in periods:
                    fr = fr[fr.bucket == strength]
                    r = _rates(fr[has[a].loc[fr.index] & has[b].loc[fr.index]])
                    sfx = "" if per == "Both" else f" {per}"
                    row.update({f"TOI{sfx}": r["TOI"], f"SOG{sfx}": r["SOG"], f"Att{sfx}": r["Att"],
                                f"SOG/60{sfx}": r["SOG/60"], f"Att/60{sfx}": r["Att/60"]})
                if row["TOI"] >= (min_pair if strength == "5v5" else min_pair / 2):
                    pairs.append(row)
    pair_tab = pd.DataFrame(pairs).sort_values(["Strength", "TOI"], ascending=[True, False]) \
        if pairs else pd.DataFrame()

    # 4. game by game: 5v5 and PP minutes alongside each key mate, plus his shots
    g = []
    for gid, fr in X.groupby("game_id", sort=False):
        f5, fp = fr[fr.bucket == "5v5"], fr[fr.bucket == "PP"]
        row = {"game_id": gid, "Season": season_label(int(fr.season.iloc[0])),
               "5v5 TOI": round(f5.secs.sum() / 60, 1), "5v5 SOG": int(f5.sog.sum()), "5v5 Att": int(f5.att.sum()),
               "PP TOI": round(fp.secs.sum() / 60, 1), "PP SOG": int(fp.sog.sum()), "PP Att": int(fp.att.sum())}
        for q in focus:
            s = ini(q)
            row[f"5v5 w/ {s}"] = round(f5.secs[has[q].loc[f5.index]].sum() / 60, 1)
        for q in focus:
            s = ini(q)
            row[f"PP w/ {s}"] = round(fp.secs[has[q].loc[fp.index]].sum() / 60, 1)
        g.append(row)
    by_game = pd.DataFrame(g)
    return {"Key mates": by_mate, "Key with-without": with_wo, "Key pairs": pair_tab, "Key mates by game": by_game}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("player", help="player id or name")
    ap.add_argument("--seasons", type=int, nargs="+", default=[C.CURRENT_SEASON - 1, C.CURRENT_SEASON],
                    help="season start years to pool, e.g. 2025 2026")
    ap.add_argument("--all-mates", action="store_true",
                    help="keep teammates who are not on the player's current team")
    ap.add_argument("--min-5v5", type=float, default=10.0, help="min 5v5 minutes to list a combo")
    ap.add_argument("--min-pp", type=float, default=3.0, help="min PP minutes to list a PP unit")
    ap.add_argument("--focus", nargs="*", default=None,
                    help="key teammates (names or surnames); default = his 8 most-used current mates")
    args = ap.parse_args()
    seasons = sorted(args.seasons)

    sg = pd.concat([_str(pd.read_parquet(C.DATA / "lake" / f"skater_games_{y}.parquet")) for y in seasons])
    sg = sg[sg.game_type == 2]
    shots = pd.concat([_str(pd.read_parquet(C.DATA / "lake" / f"shots_{y}.parquet")) for y in seasons])
    if args.player.isdigit():
        pid = int(args.player)
    else:
        hit = sg[sg.name.str.lower() == args.player.lower()]
        if hit.empty:
            hit = sg[sg.name.str.lower().str.contains(args.player.lower())]
        if hit.player.nunique() != 1:
            sys.exit(f"ambiguous / not found: {hit[['player', 'name', 'team']].drop_duplicates().to_dict('records')}")
        pid = int(hit.player.iloc[0])
    mine = sg[sg.player == pid].sort_values("date")
    pname, team_now, last = mine.name.iloc[-1], mine.team.iloc[-1], mine.season.max()
    current = set(sg[(sg.season == last) & (sg.team == team_now)].player) - {pid}
    latest = sg.sort_values("date").drop_duplicates("player", keep="last").set_index("player")
    names, pos = latest.name.to_dict(), latest.pos.to_dict()
    short = {p: n.split(" ", 1)[-1] for p, n in names.items()}
    isD = lambda p: pos.get(p) == "D"  # noqa: E731

    sec_rows, shot_rows, no_shifts = [], [], []
    my_shots = shots[shots.shooter == pid]
    for _, gm in mine.iterrows():
        gid, yr = int(gm.game_id), int(gm.season)
        res = game_seconds(yr, gid, pid)
        gs = my_shots[my_shots.game_id == gid]
        if res is None:
            no_shifts.append(gm.date)
            continue
        rows, credited = res
        for b, d, on in rows:
            sec_rows.append((yr, gid, b, d, on, 1, 0, 0, 0))
        for _, s in gs.iterrows():
            b, d, on, on_ice = credited(int(s.t), int(s.period))
            if not on_ice:  # shift chart lag: fall back to the official situation, no mates
                f, a = int(s.sk_for), int(s.sk_against)
                og, pg = not s.own_net_empty, not s.target_net_empty
                b, d, on = bucket(f, a, og, pg), state_label(f, a, og, pg), ()
            sog = s.event in ("goal", "sog")
            shot_rows.append((yr, gid, b, d, on, 0, int(sog), 1, int(s.event == "goal")))

    cols = ["season", "game_id", "bucket", "state", "mates", "secs", "sog", "att", "goal"]
    X = pd.DataFrame(sec_rows + shot_rows, columns=cols)
    gone = f"(includes a player no longer on {team_now})"
    keep_all = args.all_mates
    gone_lab = lambda t: (not keep_all) and any(q not in current for q in t)  # noqa: E731
    X["fwd"] = X.mates.map(lambda m: tuple(sorted((q for q in m if not isD(q)), key=lambda q: short.get(q, ""))))
    X["dmen"] = X.mates.map(lambda m: tuple(sorted((q for q in m if isD(q)), key=lambda q: short.get(q, ""))))
    lab = lambda t: " - ".join(short.get(q, str(q)) for q in t) if t else "(none)"  # noqa: E731
    X["F mates"] = X.fwd.map(lambda t: gone if gone_lab(t) else lab(t))
    X["D pair"] = X.dmen.map(lambda t: gone if gone_lab(t) else lab(t))
    X["Unit"] = X.apply(lambda r: gone if gone_lab(r.fwd + r.dmen) else lab(r.fwd) + " | " + lab(r.dmen), axis=1)
    X["Shape"] = X.apply(lambda r: f"{len(r.fwd) + (0 if isD(pid) else 1)}F{len(r.dmen) + (1 if isD(pid) else 0)}D",
                         axis=1)

    # ---- by strength
    order = ["5v5", "PP", "SH", "4v4/3v3", "Empty net", "All (shift games)"]
    by_bucket = with_seasons(pd.concat([X, X.assign(bucket="All (shift games)")]), "bucket", seasons)
    by_bucket = by_bucket.set_index("bucket").reindex([o for o in order if o in set(by_bucket.bucket)]).reset_index()
    by_state = summarise(X, ["season", "bucket", "state"]).sort_values(["season", "bucket", "TOI"],
                                                                       ascending=[True, True, False])

    # ---- single teammates (one row per mate per second / shot he was on for)
    single = X[["season", "game_id", "bucket", "mates", "secs", "sog", "att", "goal"]].explode("mates") \
        .dropna(subset=["mates"])
    if not keep_all:
        single = single[single.mates.isin(current)]
    single["Teammate"] = single.mates.map(lambda q: f"{names.get(q, q)} ({pos.get(q, '?')})")
    parts = []
    for b in ("All", "5v5", "PP"):
        fr = single if b == "All" else single[single.bucket == b]
        parts.append(with_seasons(fr, "Teammate", seasons).set_index("Teammate").add_prefix(f"{b} "))
    singles = pd.concat(parts, axis=1).reset_index().sort_values("All TOI", ascending=False)

    # with / without at 5v5 for each regular 5v5 mate (without = all his other 5v5 time)
    five = X[X.bucket == "5v5"]
    splits = [("", five)] + ([(f" {season_label(s)}", five[five.season == s]) for s in seasons]
                             if len(seasons) > 1 else [])
    ww = []
    for q in single[single.bucket == "5v5"].mates.unique():
        w = five.mates.map(lambda m: q in m)
        row = {"Teammate": f"{names.get(q, q)} ({pos.get(q, '?')})"}
        for tag, fr in splits:
            wm = w.loc[fr.index]
            for side, d in (("with", fr[wm]), ("w/o", fr[~wm])):
                secs = d.secs.sum()
                row[f"TOI {side}{tag}"] = round(secs / 60, 1)
                row[f"SOG/60 {side}{tag}"] = round(d.sog.sum() / secs * 3600, 1) if secs else np.nan
                row[f"Att/60 {side}{tag}"] = round(d.att.sum() / secs * 3600, 1) if secs else np.nan
        if row["TOI with"] >= args.min_5v5:
            ww.append(row)
    with_without = pd.DataFrame(ww).sort_values("TOI with", ascending=False) if ww else pd.DataFrame()

    # ---- groups: combos under the minimum are pooled into one row
    def combos(frame, key, min_toi):
        tot = frame.groupby(key).secs.sum() / 60
        small = set(tot[tot < min_toi].index) - {gone}
        fr = frame.assign(**{key: frame[key].where(~frame[key].isin(small), "(all other combos)")})
        out = with_seasons(fr, key, seasons)
        rank = out[key].isin([gone, "(all other combos)"]).astype(int)
        return out.assign(_r=rank).sort_values(["_r", "TOI"], ascending=[True, False]).drop(columns="_r")

    f_lines = combos(five, "F mates", args.min_5v5)
    d_pairs = combos(five, "D pair", args.min_5v5)
    units5 = combos(five, "Unit", args.min_5v5 / 2)
    pp = X[X.bucket == "PP"]
    pp_units = combos(pp, "Unit", args.min_pp)
    pp_units = pp_units.merge(pp.drop_duplicates("Unit")[["Unit", "Shape"]], on="Unit", how="left")
    pp_shape = with_seasons(pp, "Shape", seasons).sort_values("TOI", ascending=False)

    # ---- game log by strength (official strength from the shot table, so every game shows)
    gs = my_shots.copy()
    gs["SOG"] = gs.event.isin(["goal", "sog"]).astype(int)
    gs["k"] = np.where(gs.own_net_empty | gs.target_net_empty, "EN",
                       np.where((gs.sk_for == 5) & (gs.sk_against == 5), "5v5",
                                gs.strength.str.upper().replace({"EV": "4v4/3v3"})))
    piv = gs.pivot_table(index="game_id", columns="k", values="SOG", aggfunc=["sum", "count"], fill_value=0)
    piv.columns = [f"{'SOG' if a == 'sum' else 'Att'} {b}" for a, b in piv.columns]
    log = mine[["season", "game_id", "date", "opp", "is_home", "toi_5v5", "goals", "sog"]].merge(
        piv, left_on="game_id", right_index=True, how="left").fillna(0)
    pgm = _str(pd.read_parquet(C.DATA / "lake" / "player_games.parquet",
                               filters=[("player", "==", pid), ("season", "in", seasons)]))
    log = log.merge(pgm[["game_id", "toi", "toi_pp"]], on="game_id", how="left")
    log["Att"] = log[[c for c in log.columns if c.startswith("Att ")]].sum(axis=1)
    log["TOI"] = (log.toi / 60).round(1)
    log["5v5 TOI"] = (log.toi_5v5 / 60).round(1)
    log["PP TOI"] = (log.toi_pp / 60).round(1)
    log["Opp"] = np.where(log.is_home.astype(bool), "vs ", "@ ") + log.opp
    log["Season"] = log.season.map(season_label)
    mates5 = five.groupby("game_id")["F mates"].agg(lambda s: s.value_counts().index[0])
    log["Main 5v5 F mates"] = log.game_id.map(mates5).fillna("(no shift chart)")
    keep = ["Season", "date", "Opp", "TOI", "5v5 TOI", "PP TOI", "goals", "sog", "Att"] + \
        sorted([c for c in log.columns if c.startswith(("SOG ", "Att "))]) + ["Main 5v5 F mates"]
    log = log[keep].rename(columns={"date": "Date", "goals": "G", "sog": "SOG"})

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(str(s) for s in seasons)
    path = OUT / f"{pname.replace(' ', '_')}_{tag}.xlsx"
    # ---- key linemates
    if args.focus:
        focus = []
        for want in args.focus:
            w = want.lower().replace(".", " ").split()
            hits = [q for q in current if all(t in names.get(q, "").lower() for t in w)]
            if len(hits) != 1:
                sys.exit(f"--focus {want!r}: {[names.get(q) for q in hits] or 'no current teammate matches'}")
            focus.append(hits[0])
    else:
        focus = list(single.groupby("mates").secs.sum().sort_values(ascending=False).index[:8])
    keys = key_tables(X, focus, names, pos, seasons, args.min_5v5 / 2)
    dates = mine.set_index("game_id")[["date", "opp", "is_home"]]
    kg = keys["Key mates by game"].join(dates, on="game_id")
    kg.insert(1, "Date", kg.pop("date"))
    kg.insert(2, "Opp", np.where(kg.pop("is_home").astype(bool), "vs ", "@ ") + kg.pop("opp"))
    keys["Key mates by game"] = kg.drop(columns="game_id")

    sheets = {"By strength": by_bucket, "By state detail": by_state, "Game log": log,
              **keys,
              "Teammates": singles, "5v5 with-without": with_without, "5v5 F lines": f_lines,
              "5v5 D pairs": d_pairs, "5v5 units": units5, "PP units": pp_units, "PP shape": pp_shape}
    with pd.ExcelWriter(path) as xw:
        for nm, df in sheets.items():
            df.to_excel(xw, sheet_name=nm, index=False)

    pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_colwidth", 50)
    gp = mine.groupby("season").size().to_dict()
    print(f"{pname} ({pid}) {', '.join(f'{season_label(s)}: {gp.get(s, 0)} GP' for s in seasons)}; "
          f"through {mine.date.max()}; no shift chart: {no_shifts or 'none'}; "
          f"current {team_now} teammates: {len(current)}" + (" (all mates kept)" if keep_all else ""))
    print(f"shift-game totals SOG {int(X.sog.sum())} Att {int(X.att.sum())} | "
          f"all games SOG {gs.SOG.sum()} Att {len(gs)}")
    show = ("Key mates", "Key with-without", "Key pairs") if args.focus else \
        ("By strength", "5v5 F lines", "5v5 D pairs", "PP units", "PP shape", "5v5 with-without")
    for nm in show:
        print(f"\n== {nm}\n{sheets[nm].to_string(index=False)}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

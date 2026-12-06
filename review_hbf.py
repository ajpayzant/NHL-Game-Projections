"""Local review app for the hits / blocked shots / faceoff projections.

    review_hbf.bat          # http://localhost:8690

Reads data/backtest/hbf_review.pkl (python -m research.hbf_check, from the walk-forward backtest)
and data/live/state.pkl (the live refresh). Read-only; nothing here changes the model.
"""
from __future__ import annotations

import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import hbf
import live

st.set_page_config(page_title="Hits · Blocks · Faceoffs review", layout="wide")
PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"
STAT_COL = {"hits": ("hits", "hits_hat"), "blk": ("blk", "blk_hat"), "fo": ("fo", "fo_hat"), "fow": ("fo_w", "fow_hat")}
NICE = {"hits": "Hits", "blk": "Blocked shots", "fo": "Faceoffs taken", "fow": "Faceoffs won"}


@st.cache_resource(max_entries=1)
def review() -> dict:
    with open(C.DATA / "backtest" / "hbf_review.pkl", "rb") as fh:
        return pickle.load(fh)


@st.cache_resource(max_entries=1)
def state():
    return live.load_state()


@st.cache_data(max_entries=4)
def slate(day: str, use_dfo: bool) -> pd.DataFrame:
    s = state()
    p = live.project(s["slate"][s["slate"].date == pd.Timestamp(day)],
                     live.deployments(s, day, use_dfo=use_dfo, log=False), s)
    return p


R = review()
st.title("Hits · Blocked shots · Faceoffs")
st.caption("Pregame projections from NHL play-by-play, shift charts and box scores only. "
           "Accuracy is walk-forward: every game in 2023-24 to 2025-26 was projected by a model fitted on earlier "
           "seasons only, with the lines from the player's previous game (what is known the morning of a game).")

tab_today, tab_acc, tab_player, tab_team, tab_how = st.tabs(
    ["Today's projections", "How accurate", "Player check", "Teams", "How it works"])

# ---------------------------------------------------------------- today
with tab_today:
    s = state()
    if s is None:
        st.info("No live state yet: run the refresh (live.py).")
    else:
        days = sorted(pd.to_datetime(s["games"].date.unique()).strftime("%Y-%m-%d"))
        c1, c2, c3 = st.columns([1, 1, 2])
        day = c1.selectbox("Day", days)
        use_dfo = c2.toggle("Daily Faceoff lines", value=True, help="Off: each team's last-game lines")
        try:
            p = slate(day, use_dfo)
        except Exception as e:
            st.warning(f"Daily Faceoff unavailable ({e!r}); showing last-game lines.")
            p = slate(day, False)
        games = (p.drop_duplicates("game_id")[["game_id", "team", "opp", "is_home"]])
        labels = {r.game_id: (f"{r.opp} @ {r.team}" if r.is_home else f"{r.team} @ {r.opp}") for r in games.itertuples()}
        pick = c3.multiselect("Games", list(labels), format_func=labels.get, default=list(labels))
        p = p[p.game_id.isin(pick)]
        show = p[["name", "team", "opp", "pos", "given_line", "given_pp", "toi_hat", "hits_hat", "p_hits_1.5", "p_hits_2.5",
                  "blk_hat", "p_blk_0.5", "p_blk_1.5", "fo_hat", "fo_pct_hat", "fow_hat", "p_fow_4.5", "p_fow_6.5"]].copy()
        show.columns = ["Player", "Team", "Opp", "Pos", "Line", "PP", "TOI", "Hits", "2+ hits", "3+ hits",
                        "Blocks", "1+ blk", "2+ blk", "FO taken", "FO%", "FO won", "5+ FOW", "7+ FOW"]
        show["FO%"] = np.where(show["FO taken"] >= 1, show["FO%"], np.nan)
        st.dataframe(show.sort_values("Hits", ascending=False), hide_index=True, width="stretch", height=520,
                     column_config={**{c: st.column_config.NumberColumn(format="%.2f") for c in ("TOI", "Hits", "Blocks", "FO taken", "FO won")},
                                    "TOI": st.column_config.NumberColumn(format="%.1f"),
                                    "FO%": st.column_config.NumberColumn(format="percent"),
                                    **{c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
                                       for c in ("2+ hits", "3+ hits", "1+ blk", "2+ blk", "5+ FOW", "7+ FOW")},
                                    "Line": st.column_config.NumberColumn(format="%d"), "PP": st.column_config.NumberColumn(format="%d")})
        st.subheader("Team totals")
        co = s["coefs"]["hbf"]
        tm = p.groupby(["game_id", "team", "opp"]).agg(hits=("hits_hat", "sum"), blk=("blk_hat", "sum"),
                                                       fo=("fo_hat", "sum"), fow=("fow_hat", "sum")).reset_index()
        tm["fo_pct"] = tm.fow / tm.fo
        tm["game"] = tm.game_id.map(labels)
        tm["Hits o20.5"] = hbf.prob_over(tm.hits, co["team_alpha"]["hits"], 20.5)
        tm["Blocks o13.5"] = hbf.prob_over(tm.blk, co["team_alpha"]["blk"], 13.5)
        st.dataframe(tm[["game", "team", "hits", "Hits o20.5", "blk", "Blocks o13.5", "fow", "fo_pct"]].rename(
            columns={"game": "Game", "team": "Team", "hits": "Hits", "blk": "Blocks", "fow": "FO won", "fo_pct": "FO%"}),
            hide_index=True, width="stretch",
            column_config={"Hits": st.column_config.NumberColumn(format="%.1f"), "Blocks": st.column_config.NumberColumn(format="%.1f"),
                           "FO won": st.column_config.NumberColumn(format="%.1f"), "FO%": st.column_config.NumberColumn(format="percent"),
                           "Hits o20.5": st.column_config.NumberColumn(format="percent"),
                           "Blocks o13.5": st.column_config.NumberColumn(format="percent")})
        st.caption("Team over/under probabilities use their own spread: team totals vary more than the sum of "
                   "independent players would suggest (shared game script, scorer).")

# ---------------------------------------------------------------- accuracy
with tab_acc:
    summ = pd.DataFrame(R["summary"])
    reg = summ[summ.games == "regular season"]
    st.subheader("Model vs simple averages (regular season, per skater-game)")
    cols = st.columns(4)
    for c, k in zip(cols, ("hits", "blk", "fo", "fow")):
        lab = NICE[k] + (" (centres)" if k in ("fo", "fow") else "")
        r = reg[reg.stat == lab].set_index("method")
        c.metric(NICE[k], f"r = {r.loc['model', 'r']:.2f}",
                 f"{(1 - r.loc['model', 'deviance'] / r.loc['season-to-date', 'deviance']) * 100:.0f}% lower error than season-to-date")
    st.caption("r = correlation between projection and the actual count in a single game. Error = Poisson deviance "
               "(the right yardstick for counts); lower is better. A single game is mostly luck for hits and "
               "blocks, so r of ~0.5 is close to what is achievable.")
    t = summ.pivot_table(index=["stat", "games"], columns="method", values=["deviance", "MAE", "r"]).round(3)
    st.dataframe(t, width="stretch")

    st.subheader("Are the probabilities right?")
    cal = pd.DataFrame(R["calib"])
    k = st.radio("Stat", list(NICE), format_func=NICE.get, horizontal=True, key="cal_stat")
    ck = cal[cal.stat == k]
    rows = []
    for r in ck.itertuples():
        for i, (pp, aa) in enumerate(zip(r.dec_pred, r.dec_act)):
            rows.append({"line": f"over {r.line}", "predicted": pp, "actual": aa, "decile": i + 1})
    cd = pd.DataFrame(rows)
    base = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(x="x", y="x")
    pts = alt.Chart(cd).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("predicted:Q", title="Predicted probability (decile average)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("actual:Q", title="Actual frequency", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("line:N", title="Line", scale=alt.Scale(scheme="blues")),
        tooltip=["line", "decile", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")])
    c1, c2 = st.columns([3, 2])
    c1.altair_chart((base + pts).properties(height=380), width="stretch")
    c1.caption("Each point is a tenth of all player-games, sorted by predicted probability. On the dashed line = "
               "the probabilities are honest.")
    tab = ck[["line", "pred", "actual", "skill"]].rename(columns={"line": "Line (over)", "pred": "Avg predicted", "actual": "Actual",
                                                                 "skill": "Log-loss skill vs flat rate"})
    c2.dataframe(tab, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ("Avg predicted", "Actual", "Log-loss skill vs flat rate")})

    st.subheader("Fair to every kind of player?")
    st.caption("Projected ÷ actual totals. 1.00 = right on; within ±0.03 is noise-level.")
    ro = pd.DataFrame(R["roles"])
    ro = ro[ro.stat == k]
    ro = ro.assign(one=1.0)
    bar = alt.Chart(ro).mark_bar(color=PROJ, size=18, clip=True).encode(
        x=alt.X("role:N", title="Role (position + line slot given)", sort=None),
        y=alt.Y("ratio:Q", title="Projected ÷ actual", scale=alt.Scale(domain=[0.8, 1.2])), y2="one:Q",
        tooltip=["role", alt.Tooltip("ratio:Q", format=".3f"), alt.Tooltip("n:Q", title="player-games", format=",")])
    rule = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y="y")
    c1, c2 = st.columns(2)
    c1.altair_chart((bar + rule).properties(height=280, title="By role"), width="stretch")
    de = pd.DataFrame(R["deciles"])
    de = de[de.stat == k].assign(d1=lambda x: x.decile + 1).melt(id_vars=["d1"], value_vars=["pred", "actual"], var_name="series").replace({"pred": "Projected", "actual": "Actual"})
    ln = alt.Chart(de).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("d1:O", title="Projection decile (low → high)"),
        y=alt.Y("value:Q", title="Average per game"),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Projected", "Actual"], range=[PROJ, ACT])),
        tooltip=[alt.Tooltip("d1:O", title="decile"), "series", alt.Tooltip("value:Q", format=".2f")])
    c2.altair_chart(ln.properties(height=280, title="Low vs high projections"), width="stretch")
    se = pd.DataFrame(R["seasons"])
    st.dataframe(se.pivot(index="stat", columns="season", values="ratio").rename(index=NICE).round(3), width="stretch")

# ---------------------------------------------------------------- player
with tab_player:
    smp = R["sample"]
    ps = R["players"]
    st.caption("Pick any player to see every backtest game: what we projected that morning vs what happened.")
    names = smp.drop_duplicates("player").sort_values("name")
    c1, c2, c3 = st.columns([2, 1, 1])
    who = c1.selectbox("Player", names.player, format_func=dict(zip(names.player, names.name)).get,
                       index=int(np.flatnonzero(names.name.to_numpy() == "Brady Tkachuk")[0]) if (names.name == "Brady Tkachuk").any() else 0)
    k = c2.selectbox("Stat", list(NICE), format_func=NICE.get, key="pl_stat")
    seasons = sorted(smp.season.unique())
    sea = c3.selectbox("Season", seasons, index=len(seasons) - 1)
    g = smp[(smp.player == who) & (smp.season == sea)].sort_values("date")
    a, ph = STAT_COL[k]
    if g.empty:
        st.info("No games for this player that season.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Games", len(g))
        m2.metric("Projected total", f"{g[ph].sum():.0f}")
        m3.metric("Actual total", f"{g[a].sum():.0f}", f"{(g[a].sum() / max(g[ph].sum(), 1e-9) - 1) * 100:+.0f}% vs projection", delta_color="off")
        s2d = {"hits": "s2d_hits", "blk": "s2d_blk", "fo": "s2d_fo", "fow": "s2d_fow"}[k]
        err_m = np.abs(g[a] - g[ph]).mean(); err_s = np.abs(g[a] - g[s2d]).mean()
        m4.metric("Avg miss per game", f"{err_m:.2f}", f"{err_m - err_s:+.2f} vs season-to-date", delta_color="inverse")
        gg = g.assign(date=pd.to_datetime(g.date))
        roll = gg[["date", a, ph]].copy()
        roll["Actual (5-game avg)"] = roll[a].rolling(5, min_periods=1).mean()
        roll["Projected"] = roll[ph]
        lg = roll.melt(id_vars="date", value_vars=["Projected", "Actual (5-game avg)"], var_name="series")
        dots = alt.Chart(gg).mark_circle(color=ACT, opacity=0.35, size=40).encode(
            x="date:T", y=alt.Y(f"{a}:Q"), tooltip=[alt.Tooltip("date:T"), "opp", alt.Tooltip(f"{a}:Q", title="actual"),
                                                   alt.Tooltip(f"{ph}:Q", title="projected", format=".2f"),
                                                   alt.Tooltip("toi:Q", title="TOI sec")])
        lines = alt.Chart(lg).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=NICE[k]),
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Projected", "Actual (5-game avg)"], range=[PROJ, ACT])))
        st.altair_chart((dots + lines).properties(height=320), width="stretch")
        st.caption("Dots: each game's actual count. Lines: the morning projection and a 5-game rolling actual.")
        pcols = [c for c in g.columns if c.startswith(f"p_{k}_")]
        lines_avail = [float(c.split("_")[-1]) for c in pcols]
        L = st.select_slider("Check a line", lines_avail, value=lines_avail[min(1, len(lines_avail) - 1)])
        pc = f"p_{k}_{L}"
        hit = (g[a] > L).mean()
        st.write(f"Over {L}: projected on average **{g[pc].mean():.0%}**, actually went over **{hit:.0%}** "
                 f"({int((g[a] > L).sum())} of {len(g)} games).")
        tbl = g[["date", "opp", "given_line", "toi_hat", "toi", ph, a, pc]].copy()
        tbl["toi"] = tbl.toi / 60
        tbl["date"] = pd.to_datetime(tbl.date).dt.strftime("%Y-%m-%d")
        st.dataframe(tbl.rename(columns={"date": "Date", "opp": "Opp", "given_line": "Line", "toi_hat": "TOI proj", "toi": "TOI",
                                         ph: "Projected", a: "Actual", pc: f"P(over {L})"}).iloc[::-1],
                     hide_index=True, width="stretch", height=300,
                     column_config={"TOI proj": st.column_config.NumberColumn(format="%.1f"), "TOI": st.column_config.NumberColumn(format="%.1f"),
                                    "Projected": st.column_config.NumberColumn(format="%.2f"),
                                    f"P(over {L})": st.column_config.NumberColumn(format="percent")})
    st.subheader("All players: season totals, projected vs actual")
    sub = ps[ps.season == sea]
    if k in ("fo", "fow"):
        sub = sub[sub.P3 == "C"]
    sc = alt.Chart(sub).mark_circle(size=40, color=PROJ, opacity=0.6).encode(
        x=alt.X(f"p_{k}:Q", title="Projected season total (sum of pregame projections)"),
        y=alt.Y(f"y_{k}:Q", title="Actual season total"),
        tooltip=["name", "P3", "gp", alt.Tooltip(f"p_{k}:Q", format=".0f", title="projected"), alt.Tooltip(f"y_{k}:Q", title="actual")])
    mx = float(max(sub[f"p_{k}"].max(), sub[f"y_{k}"].max()))
    diag = alt.Chart(pd.DataFrame({"x": [0, mx]})).mark_line(color=MUTED, strokeDash=[4, 4]).encode(x="x", y="x")
    st.altair_chart((diag + sc).properties(height=420), width="stretch")
    st.caption("Players with 40+ games. On the diagonal = projected right. Hover for names.")

# ---------------------------------------------------------------- teams
with tab_team:
    tr = pd.DataFrame(R["team"])
    st.subheader("Team totals per game (sum of the projected skaters)")
    cols = st.columns(3)
    for c, r in zip(cols, tr.itertuples()):
        c.metric(NICE[r.stat], f"MAE {r.model_mae:.2f}", f"{r.model_mae - r.s2d_mae:+.2f} vs season-to-date", delta_color="inverse")
        c.caption(f"r {r.model_r:.2f} (season-to-date {r.s2d_r:.2f}); always guessing the average: MAE {r.const_mae:.2f}")
    tg = R["team_games"]
    tg = tg.assign(bin=pd.cut(tg.pct_p, [0, .44, .47, .49, .51, .53, .56, 1]))
    fo = tg.groupby("bin", observed=True).agg(pred=("pct_p", "mean"), act=("pct_y", "mean"), n=("pct_y", "size")).reset_index()
    fo["label"] = fo.bin.astype(str)
    st.subheader("Team faceoff % (projected vs actual)")
    ch = alt.Chart(fo.melt(id_vars=["label", "n"], value_vars=["pred", "act"], var_name="series").replace({"pred": "Projected", "act": "Actual"})).mark_line(
        point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("label:N", title="Projected team FO% bucket", sort=None), y=alt.Y("value:Q", title="FO%", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Projected", "Actual"], range=[PROJ, ACT])),
        tooltip=["label", "series", alt.Tooltip("value:Q", format=".1%"), "n"])
    st.altair_chart(ch.properties(height=300), width="stretch")

# ---------------------------------------------------------------- how
with tab_how:
    st.markdown("""
**Inputs (all known before puck drop)**: every player's history from NHL play-by-play (each hit, block and faceoff with
the players and strength), shift charts (who was on the ice for every shot attempt and draw), box-score ice time,
tonight's lineup and line slots (Daily Faceoff, or the last game's), both teams' recent form, and player age / size.
No betting lines or odds are used anywhere.

**Every stat starts from projected ice time** (the tool's TOI model: even strength, power play and penalty kill
separately), times the player's own rate, compared with the league at the time. League rates move — hits per 60 fell
about 25% from 2023 to 2025 — so a player's history is judged against the league in the games he played, and the
projection uses the league rate now.

| Stat | Player rate | Context that moves it (fitted, then checked out of sample) |
|---|---|---|
| Hits | 4 half-lives (5 / 20 / 80 / 160 games), weighted by the fit | opponent gets hit a lot (strong), own team without the puck, home (+4%, home scorers), PP1 −8%, line slot, size / age, playoffs +35-55% |
| Blocked shots | 80-game half-life | opponent's shot attempts (strongest), share of their shots that get blocked, own team's shots against, line slot (L1 +7%), defensive-zone starts, playoffs +11% |
| Faceoffs taken | share of team draws + share of the draws taken while on the ice (last game counts: a centre moved to wing shows up) + per-minute rate | expected draws in the game; then a team's skaters are rescaled to add up |
| Faceoff % | own FO%, heavily regressed (160-game half-life, 25 draws of prior) | opposing dressed centres (weighted by their projected draws), home +1-1.6 pts |

**Probabilities**: negative binomial around each projection, spread fitted on the training games. Team totals get
their own (wider) spread.

**Tested and left out** because they did not improve out-of-sample accuracy: rink scorer bias (real, but it does not
carry over between seasons), back-to-backs, favourite / underdog, the opposing dressed lineup in place of team
averages, centre handedness matchups, player-specific volatility.

**Limits**: a single game is mostly luck for hits and blocks. The biggest remaining error is ice time and, for
faceoffs, who actually takes the draws: with the right lineup slots the projections get noticeably better, so late
lineup news matters.
""")

"""Historical sportsbook odds for research (not used by the app):
    python -m research.market_hist lines            # totals + moneylines, every game day 2024-26
    python -m research.market_hist props N          # SOG props for the games of N game days of 2025-26

One snapshot per game day at SNAP UTC (6:45 PM ET, near the close for 7 PM starts); games that
had already started are dropped. Cached as JSON under data/odds_hist, so re-runs only fetch
what is missing. Costs (The Odds API historical): 10 credits per market per snapshot, 10 per
market per game for props, 1 per events list.
"""
import json
import sys

import pandas as pd
import requests

import config as C
import tracking

H = "https://api.the-odds-api.com/v4/historical/sports/icehockey_nhl"
OUT = C.DATA / "odds_hist"
SNAP = "22:45:00Z"
BOOKS = ",".join(tracking.HIST_BOOKS)


def get(path: str, **params) -> tuple[dict, int]:
    r = requests.get(H + path, params={"apiKey": tracking.api_key(), **params}, timeout=60)
    r.raise_for_status()
    return r.json(), int(r.headers.get("x-requests-last") or 0)


def game_days(seasons=(2024, 2025)) -> list[str]:
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["season", "game_type", "date"])
    d = tg[tg.season.isin(seasons) & (tg.game_type == 2)].date
    return sorted(pd.to_datetime(d).dt.strftime("%Y-%m-%d").unique())


def lines() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spent = 0
    for day in game_days():
        f = OUT / f"lines_{day}.json"
        if f.exists():
            continue
        d, c = get("/odds", date=f"{day}T{SNAP}", bookmakers=BOOKS, markets="h2h,totals", oddsFormat="american")
        f.write_text(json.dumps(d))
        spent += c
    print(f"lines: {len(list(OUT.glob('lines_*.json')))} days cached, {spent} credits this run")


def props(n_days: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = [d for d in game_days((2025,))][::max(1, len(game_days((2025,))) // n_days)][:n_days]
    spent = 0
    for day in days:
        ev_file = OUT / f"events_{day}.json"
        if not ev_file.exists():
            d, c = get("/events", date=f"{day}T{SNAP}")
            ev_file.write_text(json.dumps(d))
            spent += c
        events = json.loads(ev_file.read_text()).get("data", [])
        for ev in events:
            start = pd.Timestamp(ev["commence_time"])
            snap = pd.Timestamp(f"{day}T{SNAP}")
            if not (snap <= start <= snap + pd.Timedelta(hours=12)):   # that night's games only
                continue
            f = OUT / f"sog_{ev['id']}.json"
            if f.exists():
                continue
            try:
                d, c = get(f"/events/{ev['id']}/odds", date=f"{day}T{SNAP}", bookmakers=BOOKS,
                           markets="player_shots_on_goal", oddsFormat="american")
            except requests.HTTPError:
                continue
            f.write_text(json.dumps(d))
            spent += c
    print(f"props: {len(list(OUT.glob('sog_*.json')))} games cached, {spent} credits this run")


if __name__ == "__main__":
    if sys.argv[1] in ("lines", "props"):
        {"lines": lambda: lines(), "props": lambda: props(int(sys.argv[2]))}[sys.argv[1]]()


# ---- second pull: morning ("open") snapshots, closing puck lines, the other prop markets
OPEN = "14:00:00Z"          # 10 AM ET on game day
PROP_MARKETS = ["player_points", "player_goals", "player_assists", "player_power_play_points",
                "player_total_saves", "player_shots_on_goal"]


def lines_open_close() -> None:
    spent = 0
    for day in game_days():
        f = OUT / f"open_{day}.json"
        if not f.exists():
            d, c = get("/odds", date=f"{day}T{OPEN}", bookmakers=BOOKS, markets="h2h,spreads,totals", oddsFormat="american")
            f.write_text(json.dumps(d))
            spent += c
        f = OUT / f"spreads_{day}.json"
        if not f.exists():
            d, c = get("/odds", date=f"{day}T{SNAP}", bookmakers=BOOKS, markets="spreads", oddsFormat="american")
            f.write_text(json.dumps(d))
            spent += c
    print(f"open + closing spreads: {spent} credits this run")


def props_open_close(n_days: int = 60) -> None:
    """Every prop market at the open (10 AM ET) and the close (6:45 PM ET), for the games of the
    same n_days as props(); SOG at the close is already cached from props()."""
    all_days = game_days((2025,))
    days = all_days[::max(1, len(all_days) // n_days)][:n_days]
    spent = 0
    for day in days:
        ev_file = OUT / f"events_{day}.json"
        if not ev_file.exists():   # a day the first props pull never reached (no closing SOG either)
            continue
        events = json.loads(ev_file.read_text()).get("data", [])
        snap = pd.Timestamp(f"{day}T{SNAP}")
        for ev in events:
            start = pd.Timestamp(ev["commence_time"])
            if not (snap <= start <= snap + pd.Timedelta(hours=12)):
                continue
            for tag, when, mks in (("pclose", SNAP, [m for m in PROP_MARKETS if m != "player_shots_on_goal"]),
                                   ("popen", OPEN, PROP_MARKETS)):
                f = OUT / f"{tag}_{ev['id']}.json"
                if f.exists():
                    continue
                try:
                    d, c = get(f"/events/{ev['id']}/odds", date=f"{day}T{when}", bookmakers=BOOKS,
                               markets=",".join(mks), oddsFormat="american")
                except requests.HTTPError:
                    continue
                f.write_text(json.dumps(d))
                spent += c
    print(f"props open + close: {spent} credits this run")


if __name__ == "__main__" and sys.argv[1] in ("open", "propsoc"):
    (lines_open_close if sys.argv[1] == "open" else props_open_close)()

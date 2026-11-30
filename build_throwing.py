"""Build Catcher Lab's throwing leaderboards from Baseball Savant."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE = "https://baseballsavant.mlb.com/leaderboard"
FIELDS = {
    "pop_time": ("avg_pop", "pop90", .1),
    "pos2_f_exchange": ("avg_exchange", "exch90", .1),
    "pos2_f_arm_strength": ("avg_velocity", "velo90", .9),
}


def fetch(path, params):
    with requests.Session() as session:
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(f"{SOURCE}/{path}", params=params, timeout=30)
        response.raise_for_status()
        return response


def summarize(player, pitches, exchange_min, exchange_max):
    throws = [pitch for pitch in pitches if pitch["target_base"] in ("2B", "3B")
              and pitch["is_throw_held"] == 0]
    second = pd.DataFrame([pitch for pitch in throws if pitch["target_base"] == "2B"])
    row = {
        "catcher_id": player.player_id,
        "player": " ".join(reversed(player.player_name.split(", ", 1))),
        "team_name": player.team_name,
        "throw_attempts": len(throws),
    }
    for field, (average, percentile, quantile) in FIELDS.items():
        values = pd.to_numeric(second.get(field, pd.Series(dtype=float)), errors="coerce")
        if field == "pos2_f_exchange":
            values = values.loc[values.between(exchange_min, exchange_max)]
        row[average] = values.mean()
        row[percentile] = values.quantile(quantile)
    return row


def build(season):
    params = dict(season_start=season, season_end=season, game_type="Regular",
                  type="Cat", target_base="All")
    players = pd.read_csv(StringIO(fetch("catcher-throwing", {**params, "csv": "true", "n": 1}).text))

    def load(player):
        pitches = fetch(f"services/catcher-throwing/{player.player_id}", params).json()["data"]
        if len(pitches) != player.sb_attempts:
            raise ValueError(f"{season} catcher {player.player_id}: {len(pitches)} records, expected {player.sb_attempts}")
        return player, pitches

    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(load, players.itertuples(index=False)))
    exchanges = pd.to_numeric(pd.Series([
        pitch["pos2_f_exchange"]
        for _, pitches in records
        for pitch in pitches
        if pitch["target_base"] == "2B" and pitch["is_throw_held"] == 0
    ]), errors="coerce").dropna()
    exchange_min, exchange_max = exchanges.quantile([.05, .95])
    frame = pd.DataFrame([
        summarize(player, pitches, exchange_min, exchange_max)
        for player, pitches in records
    ])
    frame["exchange_min"] = exchange_min
    frame["exchange_max"] = exchange_max
    retained = exchanges.between(exchange_min, exchange_max).sum()
    print(f"{season}: kept {retained}/{len(exchanges)} exchanges ({exchange_min:.3f}–{exchange_max:.3f} s)",
          flush=True)
    frame = frame.loc[frame["throw_attempts"].gt(0)].sort_values("catcher_id")
    frame.to_csv(Path(__file__).with_name(f"throwing_{season}.csv"), index=False, float_format="%.6f")
    print(f"{season}: {len(frame)} catchers, {frame.throw_attempts.sum()} throws", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons", type=int, nargs="+")
    for year in parser.parse_args().seasons:
        build(year)

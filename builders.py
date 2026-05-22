import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from ufcscraper.ufc_scraper import UFCScraper  # type: ignore

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
SCRAPED_DIR = DATA_DIR / "scraped"
DATA_DIR.mkdir(exist_ok=True)
SCRAPED_DIR.mkdir(exist_ok=True)


def _save(df, name):
    path = DATA_DIR / name
    df.to_csv(path, index=False)
    log.info(f"Guardado: {path}  ({len(df):,} filas x {df.shape[1]} cols)")
    return df


def _scraper():
    return UFCScraper(data_folder=SCRAPED_DIR, n_sessions=1, delay=0.3)


def _ctrl_to_seconds(t):
    try:
        m, s = str(t).strip().split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return np.nan


def _finish_seconds(time_str, round_):
    try:
        m, s = str(time_str).strip().split(":")
        return (round_ - 1) * 300 + int(m) * 60 + int(s)
    except Exception:
        return np.nan


def build_fighters():
    log.info("=== build_fighters ===")
    _scraper().scrape_fighters()

    df = pd.read_csv(SCRAPED_DIR / "fighter_data.csv", dtype=str)
    df["fighter_full_name"] = (
        df["fighter_f_name"].fillna("") + " " + df["fighter_l_name"].fillna("")
    ).str.strip()

    for col in ["fighter_height_cm", "fighter_weight_lbs", "fighter_reach_cm",
                "fighter_w", "fighter_l", "fighter_d", "fighter_nc_dq"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["fighter_dob"] = pd.to_datetime(df["fighter_dob"], errors="coerce")
    today = pd.Timestamp.today()
    df["age_today"] = ((today - df["fighter_dob"]).dt.days / 365.25).round(1)
    df["total_fights"] = df[["fighter_w", "fighter_l", "fighter_d", "fighter_nc_dq"]].sum(axis=1)
    df["win_rate_career"] = (df["fighter_w"] / df["total_fights"].replace(0, np.nan)).round(4)

    return _save(df, "fighters.csv")


def build_events():
    log.info("=== build_events ===")
    _scraper().scrape_events()

    past = pd.read_csv(SCRAPED_DIR / "event_data.csv", dtype=str)
    past["is_upcoming"] = False

    upcoming_path = SCRAPED_DIR / "upcoming_event_data.csv"
    if upcoming_path.exists():
        upcoming = pd.read_csv(upcoming_path, dtype=str)
        upcoming["is_upcoming"] = True
        df = pd.concat([past, upcoming], ignore_index=True)
    else:
        df = past

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df = df.sort_values("event_date").drop_duplicates("event_id").reset_index(drop=True)

    return _save(df, "events.csv")


def build_fights():
    log.info("=== build_fights ===")
    _scraper().scrape_fights()

    df = pd.read_csv(SCRAPED_DIR / "fight_data.csv", dtype=str)

    for col in ["num_rounds", "finish_round", "scores_1", "scores_2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["total_fight_seconds"] = df.apply(
        lambda r: _finish_seconds(r["finish_time"], r["finish_round"])
        if pd.notna(r["finish_round"]) else np.nan,
        axis=1,
    )

    res = df["result"].str.lower().fillna("")
    df["ko_win"] = res.isin(["ko/tko", "ko", "tko"]).astype(int)
    df["sub_win"] = res.str.contains("sub", na=False).astype(int)
    df["decision_win"] = res.str.contains("dec", na=False).astype(int)
    df["draw"] = (df["winner"].str.lower().fillna("") == "draw").astype(int)
    df["no_contest"] = res.str.contains("nc|no contest", na=False).astype(int)
    df["fighter_1_won"] = (df["winner"] == df["fighter_1"]).astype(int)
    df["title_fight"] = (df["title_fight"].str.lower().fillna("") == "true").astype(int)

    return _save(df, "fights.csv")


def build_rounds():
    log.info("=== build_rounds ===")
    raw_path = SCRAPED_DIR / "round_data.csv"
    if not raw_path.exists():
        log.info("round_data.csv no existe, corriendo scrape_fights primero...")
        _scraper().scrape_fights()

    df = pd.read_csv(raw_path, dtype=str)

    int_cols = [
        "round", "knockdowns",
        "strikes_att", "strikes_succ",
        "head_strikes_att", "head_strikes_succ",
        "body_strikes_att", "body_strikes_succ",
        "leg_strikes_att", "leg_strikes_succ",
        "distance_strikes_att", "distance_strikes_succ",
        "ground_strikes_att", "ground_strikes_succ",
        "clinch_strikes_att", "clinch_strikes_succ",
        "total_strikes_att", "total_strikes_succ",
        "takedown_att", "takedown_succ",
        "submission_att", "reversals",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ctrl_seconds"] = df["ctrl_time"].apply(_ctrl_to_seconds)
    df["strike_acc"] = (df["strikes_succ"] / df["strikes_att"].replace(0, np.nan)).round(4)
    df["td_acc"] = (df["takedown_succ"] / df["takedown_att"].replace(0, np.nan)).round(4)
    df["head_strike_ratio"] = (df["head_strikes_succ"] / df["strikes_succ"].replace(0, np.nan)).round(4)
    df["sig_strike_share"] = (df["strikes_succ"] / df["total_strikes_succ"].replace(0, np.nan)).round(4)

    return _save(df, "rounds.csv")


def build_odds():
    log.info("=== build_odds ===")
    try:
        from ufcscraper.odds_scraper.bfo_scraper import BestFightOddsScraper  # type: ignore
    except ImportError as e:
        log.error(f"No se pudo importar BestFightOddsScraper: {e}")
        return pd.DataFrame()

    try:
        sc = BestFightOddsScraper(data_folder=SCRAPED_DIR, n_sessions=1, delay=2.0)
        sc.scrape_fighters()
        sc.scrape_fights()
    except Exception as e:
        log.error(f"Error scrapeando odds: {e}")
        return pd.DataFrame()

    odds_path = SCRAPED_DIR / "BestFightOdds_odds.csv"
    if not odds_path.exists():
        log.warning("No se genero BestFightOdds_odds.csv")
        return pd.DataFrame()

    df = pd.read_csv(odds_path, dtype=str)
    for col in ["opening", "closing_range_min", "closing_range_max"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def american_to_implied(odds):
        result = pd.Series(index=odds.index, dtype=float)
        result[odds >= 0] = 100 / (odds[odds >= 0] + 100)
        result[odds < 0] = (-odds[odds < 0]) / (-odds[odds < 0] + 100)
        return result.round(4)

    df["implied_prob_open"] = american_to_implied(df["opening"])
    df["closing_mid"] = (df["closing_range_min"] + df["closing_range_max"]) / 2
    df["implied_prob_close_mid"] = american_to_implied(df["closing_mid"])

    return _save(df, "odds.csv")


def build_dataset():
    log.info("=== build_dataset ===")

    for fname in ["fighters.csv", "events.csv", "fights.csv"]:
        if not (DATA_DIR / fname).exists():
            raise FileNotFoundError(f"Falta {fname}. Corre build_all() primero.")

    fighters = pd.read_csv(DATA_DIR / "fighters.csv")
    events = pd.read_csv(DATA_DIR / "events.csv", parse_dates=["event_date"])
    fights = pd.read_csv(DATA_DIR / "fights.csv")

    df = fights.merge(
        events[["event_id", "event_name", "event_date", "event_city", "event_country"]],
        on="event_id", how="left"
    )
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")

    fighter_cols = ["fighter_id", "fighter_full_name", "fighter_height_cm",
                    "fighter_reach_cm", "fighter_weight_lbs", "fighter_dob", "fighter_stance"]

    f1_info = fighters[fighter_cols].rename(columns={
        "fighter_id": "fighter_1",
        "fighter_full_name": "f1_name",
        "fighter_height_cm": "f1_height_cm",
        "fighter_reach_cm": "f1_reach_cm",
        "fighter_weight_lbs": "f1_weight_lbs",
        "fighter_dob": "f1_dob",
        "fighter_stance": "f1_stance",
    })
    f2_info = fighters[fighter_cols].rename(columns={
        "fighter_id": "fighter_2",
        "fighter_full_name": "f2_name",
        "fighter_height_cm": "f2_height_cm",
        "fighter_reach_cm": "f2_reach_cm",
        "fighter_weight_lbs": "f2_weight_lbs",
        "fighter_dob": "f2_dob",
        "fighter_stance": "f2_stance",
    })

    df = df.merge(f1_info, on="fighter_1", how="left")
    df = df.merge(f2_info, on="fighter_2", how="left")
    df = df.rename(columns={"fighter_1": "fighter_1_id", "fighter_2": "fighter_2_id"})

    col_order = [
        "fight_id", "event_id", "event_name", "event_date", "event_city", "event_country",
        "weight_class", "gender", "title_fight", "num_rounds", "referee",
        "fighter_1_id", "f1_name", "f1_height_cm", "f1_reach_cm", "f1_weight_lbs", "f1_dob", "f1_stance",
        "fighter_2_id", "f2_name", "f2_height_cm", "f2_reach_cm", "f2_weight_lbs", "f2_dob", "f2_stance",
        "result", "result_details", "finish_round", "finish_time", "total_fight_seconds",
        "ko_win", "sub_win", "decision_win", "draw", "no_contest",
        "fighter_1_won",
    ]
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order].sort_values("event_date").reset_index(drop=True)

    return _save(df, "dataset.csv")


def build_all(include_odds=False):
    log.info("UFC Dataset Builder - build_all")

    results = {}
    results["fighters"] = build_fighters()
    results["events"] = build_events()
    results["fights"] = build_fights()
    results["rounds"] = build_rounds()

    if include_odds:
        odds = build_odds()
        if not odds.empty:
            results["odds"] = odds

    results["dataset"] = build_dataset()

    log.info("Pipeline completo")
    for name, df in results.items():
        log.info(f"  {name}: {len(df):,} filas x {df.shape[1]} cols")
    log.info(f"Archivos en: {DATA_DIR.resolve()}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UFC Dataset Builder")
    parser.add_argument("--odds", action="store_true")
    parser.add_argument("--only", choices=["fighters", "events", "fights",
                                            "rounds", "odds", "dataset"])
    args = parser.parse_args()

    if args.only:
        fn_map = {
            "fighters": build_fighters,
            "events": build_events,
            "fights": build_fights,
            "rounds": build_rounds,
            "odds": build_odds,
            "dataset": build_dataset,
        }
        fn_map[args.only]()
    else:
        build_all(include_odds=args.odds)
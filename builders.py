"""
builders.py — UFC Dataset Builder
==================================
Construye y guarda en data/ los siguientes archivos CSV:

    data/fighters.csv       — perfil y stats carrera de cada peleador
    data/events.csv         — todos los eventos UFC
    data/fights.csv         — resultado de cada pelea
    data/rounds.csv         — stats por ronda y por peleador
    data/odds.csv           — odds de apertura y cierre (requiere Selenium)
    data/dataset.csv        — dataset final ML-ready (una fila = una pelea)

Uso rápido
----------
    from builders import build_all
    build_all()                        # corre todo, sin odds
    build_all(include_odds=True)       # incluye scraping de BestFightOdds

Uso por partes
--------------
    from builders import (
        build_fighters, build_events,
        build_fights, build_rounds,
        build_odds, build_dataset
    )
    build_fighters()
    build_events()
    build_fights()
    build_rounds()
    build_dataset()
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from ufcscraper.ufc_scraper import UFCScraper #type: ignore

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

SCRAPED_DIR = DATA_DIR / "scraped"   # archivos crudos de ufcscraper
SCRAPED_DIR.mkdir(exist_ok=True)


# Aux

def _save(df: pd.DataFrame, name: str) -> Path:
    path = DATA_DIR / name
    df.to_csv(path, index=False)
    log.info(f"Guardado: {path}  ({len(df):,} filas × {df.shape[1]} cols)")
    return path


def _scraper() -> UFCScraper:
    # n_sessions=1 evita multiprocessing, que falla en Windows/Jupyter
    # por no poder serializar closures con pickle (spawn context).
    return UFCScraper(data_folder=SCRAPED_DIR, n_sessions=1, delay=0.3)


def _ctrl_to_seconds(t: str) -> Optional[float]:
    """'4:37' → 277.0, NaN → NaN"""
    try:
        m, s = str(t).strip().split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return np.nan


def _finish_seconds(time_str: str, round_: int) -> Optional[float]:
    """Segundos totales transcurridos hasta el final de la pelea."""
    try:
        m, s = str(time_str).strip().split(":")
        return (round_ - 1) * 300 + int(m) * 60 + int(s)
    except Exception:
        return np.nan


# Fighters

def build_fighters() -> pd.DataFrame:
    """
    Scrapea todos los peleadores de ufcstats.com y genera fighters.csv.

    Columnas producidas
    -------------------
    fighter_id, fighter_f_name, fighter_l_name, fighter_nickname,
    fighter_height_cm, fighter_weight_lbs, fighter_reach_cm,
    fighter_stance, fighter_dob,
    fighter_w, fighter_l, fighter_d, fighter_nc_dq,
    fighter_full_name, age_today
    """
    log.info("=== build_fighters ===")
    sc = _scraper()
    sc.scrape_fighters()

    raw_path = SCRAPED_DIR / "fighter_data.csv"
    df = pd.read_csv(raw_path, dtype=str)

    # Nombres
    df["fighter_full_name"] = (
        df["fighter_f_name"].fillna("") + " " + df["fighter_l_name"].fillna("")
    ).str.strip()

    # Tipos numéricos
    for col in ["fighter_height_cm", "fighter_weight_lbs", "fighter_reach_cm",
                "fighter_w", "fighter_l", "fighter_d", "fighter_nc_dq"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fecha de nacimiento → edad actual
    df["fighter_dob"] = pd.to_datetime(df["fighter_dob"], errors="coerce")
    today = pd.Timestamp.today()
    df["age_today"] = ((today - df["fighter_dob"]).dt.days / 365.25).round(1)

    # Record total
    df["total_fights"] = df[["fighter_w", "fighter_l", "fighter_d", "fighter_nc_dq"]].sum(axis=1)
    df["win_rate_career"] = (df["fighter_w"] / df["total_fights"].replace(0, np.nan)).round(4)

    return _save(df, "fighters.csv") and df

#Events

def build_events() -> pd.DataFrame:
    """
    Scrapea todos los eventos UFC (históricos + próximos).

    Columnas producidas
    -------------------
    event_id, event_name, event_date, event_city,
    event_state, event_country, is_upcoming
    """
    log.info("=== build_events ===")
    sc = _scraper()
    sc.scrape_events()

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

    return _save(df, "events.csv") and df

#Fights

def build_fights() -> pd.DataFrame:
    """
    Scrapea todas las peleas y enriquece con columnas derivadas.

    Columnas producidas
    -------------------
    fight_id, event_id, referee,
    fighter_1, fighter_2, winner,
    num_rounds, title_fight, weight_class, gender,
    result, result_details,
    finish_round, finish_time, time_format,
    scores_1, scores_2,
    — derivadas —
    total_fight_seconds, decision_win, ko_win, sub_win,
    went_to_decision, fighter_1_won (bool), draw
    """
    log.info("=== build_fights ===")
    sc = _scraper()
    sc.scrape_fights()

    df = pd.read_csv(SCRAPED_DIR / "fight_data.csv", dtype=str)

    # Numéricos
    for col in ["num_rounds", "finish_round", "scores_1", "scores_2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Segundos totales de pelea
    df["total_fight_seconds"] = df.apply(
        lambda r: _finish_seconds(r["finish_time"], r["finish_round"])
        if pd.notna(r["finish_round"]) else np.nan,
        axis=1,
    )

    # Flags de resultado
    res = df["result"].str.lower().fillna("")
    df["ko_win"]       = res.isin(["ko/tko", "ko", "tko"]).astype(int)
    df["sub_win"]      = res.str.contains("sub", na=False).astype(int)
    df["decision_win"] = res.str.contains("dec", na=False).astype(int)
    df["draw"]         = (df["winner"].str.lower().fillna("") == "draw").astype(int)
    df["no_contest"]   = res.str.contains("nc|no contest", na=False).astype(int)
    df["went_to_decision"] = df["decision_win"]

    # Booleano ganador
    df["fighter_1_won"] = (df["winner"] == df["fighter_1"]).astype(int)

    # Title fight como booleano
    df["title_fight"] = (df["title_fight"].str.lower().fillna("") == "true").astype(int)

    return _save(df, "fights.csv") and df

#Rounds (stats por peleador y por ronda)

def build_rounds() -> pd.DataFrame:
    """
    Scrapea stats round-by-round por peleador.

    Columnas producidas
    -------------------
    fight_id, fighter_id, round,
    knockdowns,
    strikes_att, strikes_succ,            ← significativos
    head_strikes_att/succ,
    body_strikes_att/succ,
    leg_strikes_att/succ,
    distance_strikes_att/succ,
    ground_strikes_att/succ,
    clinch_strikes_att/succ,
    total_strikes_att/succ,               ← totales (sig + no sig)
    takedown_att, takedown_succ,
    submission_att, reversals,
    ctrl_time (str), ctrl_seconds (float),
    — ratios derivados —
    strike_acc, td_acc, head_strike_ratio,
    sig_strike_share (sig / total)
    """
    log.info("=== build_rounds ===")
    # scrape_fights() ya produce round_data.csv como efecto secundario
    raw_path = SCRAPED_DIR / "round_data.csv"
    if not raw_path.exists():
        log.info("round_data.csv no existe, corriendo scrape_fights primero...")
        sc = _scraper()
        sc.scrape_fights()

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

    # Ctrl time en segundos
    df["ctrl_seconds"] = df["ctrl_time"].apply(_ctrl_to_seconds)

    # Ratios
    df["strike_acc"]         = (df["strikes_succ"]  / df["strikes_att"].replace(0, np.nan)).round(4)
    df["td_acc"]             = (df["takedown_succ"] / df["takedown_att"].replace(0, np.nan)).round(4)
    df["head_strike_ratio"]  = (df["head_strikes_succ"] / df["strikes_succ"].replace(0, np.nan)).round(4)
    df["sig_strike_share"]   = (df["strikes_succ"] / df["total_strikes_succ"].replace(0, np.nan)).round(4)

    return _save(df, "rounds.csv") and df


#ODDS  (opcional — requiere Selenium + Chrome)

def build_odds() -> pd.DataFrame:
    """
    Scrapea odds de BestFightOdds usando Selenium.
    Requiere: pip install selenium  +  ChromeDriver en PATH.

    Columnas producidas
    -------------------
    fight_id, fighter_id,
    opening, closing_range_min, closing_range_max,
    — derivadas —
    implied_prob_open, implied_prob_close_mid
    """
    log.info("=== build_odds ===")
    try:
        from ufcscraper.odds_scraper.bfo_scraper import BestFightOddsScraper #type: ignore
    except ImportError as e:
        log.error(f"No se pudo importar BestFightOddsScraper: {e}")
        log.error("Instalá selenium: pip install selenium")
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
        log.warning("No se generó BestFightOdds_odds.csv")
        return pd.DataFrame()

    df = pd.read_csv(odds_path, dtype=str)
    for col in ["opening", "closing_range_min", "closing_range_max"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def american_to_implied(odds: pd.Series) -> pd.Series:
        pos = odds[odds >= 0]
        neg = odds[odds < 0]
        result = pd.Series(index=odds.index, dtype=float)
        result[odds >= 0] = 100 / (pos + 100)
        result[odds < 0]  = (-neg) / (-neg + 100)
        return result.round(4)

    df["implied_prob_open"]      = american_to_implied(df["opening"])
    df["closing_mid"]            = (df["closing_range_min"] + df["closing_range_max"]) / 2
    df["implied_prob_close_mid"] = american_to_implied(df["closing_mid"])

    return _save(df, "odds.csv") and df

#Build dataset final con features pre-pelea (sin data leakage) y target

def build_dataset() -> pd.DataFrame:
    """
    Construye dataset.csv: una fila por pelea con todas las features
    de ambos peleadores calculadas con historial PREVIO a esa pelea
    (sin data leakage).

    Requiere que fighters.csv, events.csv, fights.csv y rounds.csv
    ya existan en data/. Corré build_all() primero si no existen.

    Features por peleador (prefijo f1_ / f2_)
    ------------------------------------------
    Físicas:       height_cm, reach_cm, weight_lbs, age_at_fight, stance_*
    Carrera:       total_fights_before, wins_before, losses_before,
                   win_rate_before, current_streak,
                   ko_win_rate, sub_win_rate, dec_win_rate,
                   ko_loss_rate, days_since_last_fight
    Striking:      slpm, sapm, str_acc, str_def,
                   head_str_ratio, body_str_ratio, leg_str_ratio,
                   distance_str_ratio, clinch_str_ratio, ground_str_ratio,
                   kd_per_fight, sig_str_share
    Grappling:     td_avg, td_acc, td_def, sub_avg,
                   ctrl_sec_avg, reversals_avg

    Features de la pelea
    --------------------
    weight_class, gender, title_fight, num_rounds, referee

    Diferencias (diff_*)
    --------------------
    diff_<feature> = f1_<feature> - f2_<feature>  para todas las numéricas

    Target
    ------
    fighter_1_won  (1 = ganó el fighter_1, 0 = ganó el fighter_2)
    """
    log.info("=== build_dataset ===")

    #Cargar tablas base 
    required = ["fighters.csv", "events.csv", "fights.csv", "rounds.csv"]
    for fname in required:
        if not (DATA_DIR / fname).exists():
            raise FileNotFoundError(
                f"Falta {fname}. Corré build_all() antes de build_dataset()."
            )

    fighters = pd.read_csv(DATA_DIR / "fighters.csv")
    events   = pd.read_csv(DATA_DIR / "events.csv",  parse_dates=["event_date"])
    fights   = pd.read_csv(DATA_DIR / "fights.csv")
    rounds   = pd.read_csv(DATA_DIR / "rounds.csv")

    # Agregar fecha al fight
    fights = fights.merge(
        events[["event_id", "event_date"]], on="event_id", how="left"
    )
    fights["event_date"] = pd.to_datetime(fights["event_date"], errors="coerce")
    fights = fights.sort_values("event_date").reset_index(drop=True)

    # Stats agregadas por peleador (de rounds) 
    agg_rounds = (
        rounds.groupby(["fight_id", "fighter_id"])
        .agg(
            r_knockdowns        =("knockdowns",          "sum"),
            r_strikes_succ      =("strikes_succ",        "sum"),
            r_strikes_att       =("strikes_att",         "sum"),
            r_head_succ         =("head_strikes_succ",   "sum"),
            r_body_succ         =("body_strikes_succ",   "sum"),
            r_leg_succ          =("leg_strikes_succ",    "sum"),
            r_distance_succ     =("distance_strikes_succ","sum"),
            r_clinch_succ       =("clinch_strikes_succ", "sum"),
            r_ground_succ       =("ground_strikes_succ", "sum"),
            r_total_succ        =("total_strikes_succ",  "sum"),
            r_td_succ           =("takedown_succ",       "sum"),
            r_td_att            =("takedown_att",        "sum"),
            r_sub_att           =("submission_att",      "sum"),
            r_reversals         =("reversals",           "sum"),
            r_ctrl_seconds      =("ctrl_seconds",        "sum"),
        )
        .reset_index()
    )

    # Tabla larga: un peleador por fila 

    f1 = fights[["fight_id", "event_date", "fighter_1", "fighter_2",
                 "fighter_1_won", "ko_win", "sub_win", "decision_win",
                 "draw", "no_contest", "total_fight_seconds",
                 "weight_class", "gender", "title_fight", "num_rounds", "referee"]].copy()
    f1 = f1.rename(columns={"fighter_1": "fighter_id", "fighter_2": "opponent_id"})
    f1["won"]      = f1["fighter_1_won"]
    f1["ko_result"]  = f1["ko_win"]  * f1["won"]
    f1["sub_result"] = f1["sub_win"] * f1["won"]
    f1["dec_result"] = f1["decision_win"] * f1["won"]
    f1["ko_loss"]  = f1["ko_win"]  * (1 - f1["won"])
    f1["sub_loss"] = f1["sub_win"] * (1 - f1["won"])

    f2 = fights[["fight_id", "event_date", "fighter_2", "fighter_1",
                 "fighter_1_won", "ko_win", "sub_win", "decision_win",
                 "draw", "no_contest", "total_fight_seconds",
                 "weight_class", "gender", "title_fight", "num_rounds", "referee"]].copy()
    f2 = f2.rename(columns={"fighter_2": "fighter_id", "fighter_1": "opponent_id"})
    f2["won"]       = 1 - f2["fighter_1_won"]
    f2["ko_result"]  = f2["ko_win"]  * f2["won"]
    f2["sub_result"] = f2["sub_win"] * f2["won"]
    f2["dec_result"] = f2["decision_win"] * f2["won"]
    f2["ko_loss"]   = f2["ko_win"]  * (1 - f2["won"])
    f2["sub_loss"]  = f2["sub_win"] * (1 - f2["won"])

    long_df = (
        pd.concat([f1, f2], ignore_index=True)
        .merge(agg_rounds, on=["fight_id", "fighter_id"], how="left")
        .sort_values("event_date")
        .reset_index(drop=True)
    )

    # Función: stats históricas PREVIAS a una fecha 
    def _prefight_stats(fighter_hist: pd.DataFrame) -> dict:
        n = len(fighter_hist)
        if n == 0:
            return {}

        fight_time_total = fighter_hist["total_fight_seconds"].sum()

        def per_min(col):
            return (
                fighter_hist[col].sum() / (fight_time_total / 60)
                if fight_time_total > 0 else np.nan
            )

        def per_fight(col):
            return fighter_hist[col].mean()

        succ = fighter_hist["r_strikes_succ"].sum()
        att  = fighter_hist["r_strikes_att"].sum()
        td_s = fighter_hist["r_td_succ"].sum()
        td_a = fighter_hist["r_td_att"].sum()
        tot  = fighter_hist["r_total_succ"].sum()

        return {
            "total_fights_before": n,
            "wins_before":         int(fighter_hist["won"].sum()),
            "losses_before":       int((1 - fighter_hist["won"]).sum()),
            "win_rate_before":     fighter_hist["won"].mean(),
            "ko_win_rate":         fighter_hist["ko_result"].mean(),
            "sub_win_rate":        fighter_hist["sub_result"].mean(),
            "dec_win_rate":        fighter_hist["dec_result"].mean(),
            "ko_loss_rate":        fighter_hist["ko_loss"].mean(),
            "sub_loss_rate":       fighter_hist["sub_loss"].mean(),
            # Striking
            "slpm":                per_min("r_strikes_succ"),
            "sapm":                per_min("r_strikes_succ"),   # desde perspectiva oponente — se calcula abajo
            "str_acc":             succ / att if att > 0 else np.nan,
            "kd_per_fight":        per_fight("r_knockdowns"),
            "head_str_ratio":      fighter_hist["r_head_succ"].sum() / succ if succ > 0 else np.nan,
            "body_str_ratio":      fighter_hist["r_body_succ"].sum() / succ if succ > 0 else np.nan,
            "leg_str_ratio":       fighter_hist["r_leg_succ"].sum()  / succ if succ > 0 else np.nan,
            "distance_str_ratio":  fighter_hist["r_distance_succ"].sum() / succ if succ > 0 else np.nan,
            "clinch_str_ratio":    fighter_hist["r_clinch_succ"].sum()   / succ if succ > 0 else np.nan,
            "ground_str_ratio":    fighter_hist["r_ground_succ"].sum()   / succ if succ > 0 else np.nan,
            "sig_str_share":       succ / tot if tot > 0 else np.nan,
            # Grappling
            "td_avg":              per_min("r_td_succ"),
            "td_acc":              td_s / td_a if td_a > 0 else np.nan,
            "sub_avg":             per_fight("r_sub_att"),
            "ctrl_sec_avg":        per_fight("r_ctrl_seconds"),
            "reversals_avg":       per_fight("r_reversals"),
            # Tiempo promedio de pelea
            "avg_fight_seconds":   fighter_hist["total_fight_seconds"].mean(),
        }

    def _current_streak(fighter_hist: pd.DataFrame) -> int:
        """Racha actual: positivo = victorias consecutivas, negativo = derrotas."""
        results = fighter_hist.sort_values("event_date", ascending=False)["won"].tolist()
        if not results:
            return 0
        streak = 1 if results[0] == 1 else -1
        for r in results[1:]:
            if (streak > 0 and r == 1) or (streak < 0 and r == 0):
                streak += 1 if r == 1 else -1
            else:
                break
        return streak

    # Construir features pre-pelea para cada pelea
    log.info("Calculando features pre-pelea (puede tardar unos minutos)...")

    # Indexar long_df por peleador para velocidad
    fighter_groups = {fid: grp for fid, grp in long_df.groupby("fighter_id")}

    rows = []
    for _, fight in fights.iterrows():
        date   = fight["event_date"]
        fid1   = fight["fighter_1"]
        fid2   = fight["fighter_2"]

        def hist_before(fid):
            grp = fighter_groups.get(fid, pd.DataFrame())
            if grp.empty:
                return grp
            return grp[grp["event_date"] < date]

        hist1 = hist_before(fid1)
        hist2 = hist_before(fid2)

        # sapm = strikes absorbidos = strikes conectados por el oponente
        def _sapm(own_hist, opp_hist):
            # Buscamos los rounds donde el oponente peleó contra este peleador
            opp_as_opponent = long_df[
                (long_df["opponent_id"] == own_hist["fighter_id"].iloc[0])
                & (long_df["event_date"] < date)
            ] if not own_hist.empty else pd.DataFrame()
            time_total = own_hist["total_fight_seconds"].sum() if not own_hist.empty else 0
            if time_total > 0 and not opp_as_opponent.empty:
                return opp_as_opponent["r_strikes_succ"].sum() / (time_total / 60)
            return np.nan

        stats1 = _prefight_stats(hist1)
        stats2 = _prefight_stats(hist2)

        # Enriquecer con sapm correcto
        stats1["sapm"] = _sapm(hist1, hist2) if not hist1.empty else np.nan
        stats2["sapm"] = _sapm(hist2, hist1) if not hist2.empty else np.nan

        # Días desde última pelea
        def _days_since_last(hist):
            if hist.empty:
                return np.nan
            last = hist["event_date"].max()
            return (date - last).days if pd.notna(last) else np.nan

        stats1["current_streak"]       = _current_streak(hist1)
        stats2["current_streak"]       = _current_streak(hist2)
        stats1["days_since_last_fight"] = _days_since_last(hist1)
        stats2["days_since_last_fight"] = _days_since_last(hist2)

        # Features físicas del peleador (de fighters.csv)
        def _physical(fid):
            row = fighters[fighters["fighter_id"] == fid]
            if row.empty:
                return {}
            r = row.iloc[0]
            age = (
                (date - pd.to_datetime(r.get("fighter_dob"), errors="coerce")).days / 365.25
                if pd.notna(r.get("fighter_dob")) else np.nan
            )
            stance = str(r.get("fighter_stance", "")).lower()
            return {
                "height_cm":    r.get("fighter_height_cm"),
                "reach_cm":     r.get("fighter_reach_cm"),
                "weight_lbs":   r.get("fighter_weight_lbs"),
                "age_at_fight": round(age, 1) if not np.isnan(age) else np.nan,
                "stance_orthodox":  int(stance == "orthodox"),
                "stance_southpaw":  int(stance == "southpaw"),
                "stance_switch":    int(stance == "switch"),
            }

        phys1 = _physical(fid1)
        phys2 = _physical(fid2)

        all1 = {**phys1, **stats1}
        all2 = {**phys2, **stats2}

        row_dict = {
            "fight_id":       fight["fight_id"],
            "event_id":       fight["event_id"],
            "event_date":     date,
            "fighter_1_id":   fid1,
            "fighter_2_id":   fid2,
            "weight_class":   fight.get("weight_class"),
            "gender":         fight.get("gender"),
            "title_fight":    fight.get("title_fight"),
            "num_rounds":     fight.get("num_rounds"),
            "referee":        fight.get("referee"),
            "finish_round":   fight.get("finish_round"),
            "finish_time":    fight.get("finish_time"),
            "result":         fight.get("result"),
            "result_details": fight.get("result_details"),
            "total_fight_seconds": fight.get("total_fight_seconds"),
            # target
            "fighter_1_won":  fight.get("fighter_1_won"),
            # features f1
            **{f"f1_{k}": v for k, v in all1.items()},
            # features f2
            **{f"f2_{k}": v for k, v in all2.items()},
        }
        rows.append(row_dict)

    df = pd.DataFrame(rows)


    #Deltas
    feature_cols = [c.replace("f1_", "") for c in df.columns if c.startswith("f1_")]
    for feat in feature_cols:
        c1, c2 = f"f1_{feat}", f"f2_{feat}"
        if c1 in df.columns and c2 in df.columns:
            try:
                df[f"diff_{feat}"] = pd.to_numeric(df[c1], errors="coerce") \
                                   - pd.to_numeric(df[c2], errors="coerce")
            except Exception:
                pass

    #Odds 
    odds_path = DATA_DIR / "odds.csv"
    if odds_path.exists():
        odds = pd.read_csv(odds_path)
        odds_f1 = odds.rename(columns={
            "fighter_id": "fighter_1_id",
            "opening": "f1_odds_opening",
            "closing_range_min": "f1_odds_close_min",
            "closing_range_max": "f1_odds_close_max",
            "implied_prob_open": "f1_implied_prob_open",
            "implied_prob_close_mid": "f1_implied_prob_close",
        })
        odds_f2 = odds.rename(columns={
            "fighter_id": "fighter_2_id",
            "opening": "f2_odds_opening",
            "closing_range_min": "f2_odds_close_min",
            "closing_range_max": "f2_odds_close_max",
            "implied_prob_open": "f2_implied_prob_open",
            "implied_prob_close_mid": "f2_implied_prob_close",
        })
        df = df.merge(odds_f1[["fight_id", "fighter_1_id",
                                "f1_odds_opening", "f1_odds_close_min", "f1_odds_close_max",
                                "f1_implied_prob_open", "f1_implied_prob_close"]],
                      on=["fight_id", "fighter_1_id"], how="left")
        df = df.merge(odds_f2[["fight_id", "fighter_2_id",
                                "f2_odds_opening", "f2_odds_close_min", "f2_odds_close_max",
                                "f2_implied_prob_open", "f2_implied_prob_close"]],
                      on=["fight_id", "fighter_2_id"], how="left")
        log.info("Odds incorporadas al dataset.")

    df = df.sort_values("event_date").reset_index(drop=True)
    return _save(df, "dataset.csv") and df


# Pipeline completo: corre todo en orden y muestra resumen final

def build_all(include_odds: bool = False) -> dict[str, pd.DataFrame]:
    """
    Corre el pipeline completo en orden:
        fighters → events → fights → rounds → [odds] → dataset

    Parámetros
    ----------
    include_odds : bool
        Si True, intenta scrapeaar BestFightOdds (requiere Selenium + Chrome).

    Retorna
    -------
    dict con DataFrames: "fighters", "events", "fights", "rounds", "dataset"
    (y "odds" si include_odds=True y tuvo éxito).
    """
    log.info("UFC Dataset Builder - build_all")

    results = {}
    results["fighters"] = build_fighters()
    results["events"]   = build_events()
    results["fights"]   = build_fights()
    results["rounds"]   = build_rounds()

    if include_odds:
        odds = build_odds()
        if not odds.empty:
            results["odds"] = odds

    results["dataset"] = build_dataset()

    log.info("Pipeline completo")
    for name, df in results.items():
        log.info(f"  {name:<12} {len(df):>6,} filas x {df.shape[1]:>3} cols")
    log.info(f"Archivos en: {DATA_DIR.resolve()}")

    return results


# Ejecucion directa
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UFC Dataset Builder")
    parser.add_argument("--odds", action="store_true",
                        help="Incluir scraping de odds (requiere Selenium)")
    parser.add_argument("--only", choices=["fighters", "events", "fights",
                                            "rounds", "odds", "dataset"],
                        help="Correr solo una parte del pipeline")
    args = parser.parse_args()

    if args.only:
        fn_map = {
            "fighters": build_fighters,
            "events":   build_events,
            "fights":   build_fights,
            "rounds":   build_rounds,
            "odds":     build_odds,
            "dataset":  build_dataset,
        }
        fn_map[args.only]()
    else:
        build_all(include_odds=args.odds)
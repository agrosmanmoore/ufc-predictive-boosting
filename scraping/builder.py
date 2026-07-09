import logging
import warnings
from pathlib import Path
from typing import Optional

import bs4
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

DATA_DIR = Path(__file__).parent.parent / "data"  # builder.py vive en scraping/, data/ en la raiz del proyecto
SCRAPED_DIR = DATA_DIR / "scraped"
DATA_DIR.mkdir(exist_ok=True)
SCRAPED_DIR.mkdir(exist_ok=True)

# transporte: ufcstats ahora sirve un challenge JS de proof of work que requests
# no puede pasar (devuelve una pagina "Checking your browser"). Parcheamos la capa
# de fetch de ufcscraper. Probamos cloudscraper primero (rapido, funciona en
# notebook); si no resuelve el challenge caemos a playwright (navegador real, hay
# que correrlo como script desde la terminal, no desde Jupyter).

WEB_URL = "http://www.ufcstats.com"
_PROBE_URL = f"{WEB_URL}/statistics/events/completed?page=all"
_CHALLENGE_MARKERS = ("Checking your browser", "<title>Loading")

_transport_ready = False
_pw_objs = {}


def _looks_blocked(html):
    if not html or len(html) < 5000:
        return True
    return any(m in html for m in _CHALLENGE_MARKERS)


def _build_cloudscraper_transport():
    import time

    import cloudscraper

    solver = cloudscraper.create_scraper(
        browser={"browser": "chrome", "platform": "windows", "mobile": False}
    )

    try:
        probe = solver.get(_PROBE_URL, timeout=30).text
    except Exception:
        probe = ""

    if _looks_blocked(probe):
        return None

    def link_to_soup(url, session=None, delay=0):
        if delay:
            time.sleep(delay)
        return bs4.BeautifulSoup(solver.get(url, timeout=30).text, "lxml")

    def links_to_soups(urls, n_sessions=1, delay=0):
        for url in urls:
            if delay:
                time.sleep(delay)
            yield url, bs4.BeautifulSoup(solver.get(url, timeout=30).text, "lxml")

    return link_to_soup, links_to_soups


def _build_playwright_transport():
    import time

    from playwright.sync_api import sync_playwright

    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True)
    ctx = browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    )
    page = ctx.new_page()
    page.set_default_timeout(60000)

    # mantener referencias vivas para que no las cierre el garbage collector
    _pw_objs["pw"] = pw
    _pw_objs["browser"] = browser
    _pw_objs["ctx"] = ctx
    _pw_objs["page"] = page

    def get_html(url):
        page.goto(url, wait_until="domcontentloaded")
        try:
            page.wait_for_function(
                "!document.title.includes('Loading') && "
                "!document.body.innerText.includes('Checking your browser')",
                timeout=20000,
            )
        except Exception:
            time.sleep(2)
        return page.content()

    def link_to_soup(url, session=None, delay=0):
        if delay:
            time.sleep(delay)
        return bs4.BeautifulSoup(get_html(url), "lxml")

    def links_to_soups(urls, n_sessions=1, delay=0):
        for url in urls:
            if delay:
                time.sleep(delay)
            yield url, bs4.BeautifulSoup(get_html(url), "lxml")

    return link_to_soup, links_to_soups


def _patch_modules(link_to_soup, links_to_soups):
    # los modulos consumidores importan las funciones por nombre al cargarse,
    # asi que hay que reemplazar el nombre en cada namespace, no solo en utils
    import ufcscraper.event_scraper as e
    import ufcscraper.fight_scraper as f
    import ufcscraper.fighter_scraper as g
    import ufcscraper.utils as u

    for mod in (u, e, f, g):
        if hasattr(mod, "link_to_soup"):
            mod.link_to_soup = link_to_soup
        if hasattr(mod, "links_to_soups"):
            mod.links_to_soups = links_to_soups


def _install_transport():
    global _transport_ready
    if _transport_ready:
        return

    transport = _build_cloudscraper_transport()
    if transport is not None:
        log.info("Transporte: cloudscraper resolvio el challenge")
    else:
        log.info("Transporte: cloudscraper no alcanzo, usando playwright")
        transport = _build_playwright_transport()

    _patch_modules(*transport)
    _transport_ready = True


def _save(df, name):
    path = DATA_DIR / name
    df.to_csv(path, index=False)
    log.info(f"Guardado: {path}  ({len(df):,} filas x {df.shape[1]} cols)")
    return df


def _scraper():
    _install_transport()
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


def build_fights(get_all_events=False):
    log.info("=== build_fights ===")
    _scraper().scrape_fights(get_all_events=get_all_events)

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
        from bfo_windows import BFOScraperWindows
    except ImportError as e:
        log.error(f"No se pudo importar BFOScraperWindows: {e}")
        return pd.DataFrame()

    try:
        sc = BFOScraperWindows(data_folder=SCRAPED_DIR, n_sessions=3, delay=1.0)
        sc.scrape_BFO_odds()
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


def build_all(include_odds=True, get_all_events=False):
    log.info("UFC Dataset Builder - build_all")

    results = {}
    results["fighters"] = build_fighters()
    results["events"] = build_events()
    results["fights"] = build_fights(get_all_events=get_all_events)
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
    parser.add_argument("--all-events", action="store_true",
                        help="re-revisa todos los eventos para tapar peleas faltantes")
    parser.add_argument("--only", choices=["fighters", "events", "fights",
                                            "rounds", "odds", "dataset"])
    args = parser.parse_args()

    if args.only:
        if args.only == "fights":
            build_fights(get_all_events=args.all_events)
        else:
            fn_map = {
                "fighters": build_fighters,
                "events": build_events,
                "rounds": build_rounds,
                "odds": build_odds,
                "dataset": build_dataset,
            }
            fn_map[args.only]()
    else:
        build_all(include_odds=args.odds, get_all_events=args.all_events)
import unicodedata
import numpy as np
import pandas as pd


def build_long_df(fights, rounds, dataset):
    """Arma un DataFrame "long" (una fila por pelea-peleador, ambos lados) con resultado y agregados de rounds.

    Es la base sobre la que se calculan todos los historiales pre-pelea (record,
    striking, grappling, rachas, dias de inactividad): para cada pelea genera una fila
    desde la perspectiva de cada peleador (con su oponente, si gano, y como gano/perdio),
    y le suma los totales de rounds agregados (golpes, takedowns, control, etc.).

    Args:
        fights: DataFrame de peleas (fight_id, fighter_1/2, resultado, duracion).
        rounds: DataFrame de estadisticas por round (fight_id, fighter_id, golpes,
            takedowns, control, etc.).
        dataset: DataFrame con fight_id + event_date, para pegarle la fecha a `fights`.

    Returns:
        DataFrame ordenado por fecha, con dos filas por pelea (una por peleador) y las
        columnas de resultado + agregados de rounds (prefijo `r_`).
    """
    fights = fights.merge(
        dataset[["fight_id", "event_date"]].drop_duplicates(),
        on="fight_id", how="left"
    )
    fights["event_date"] = pd.to_datetime(fights["event_date"], errors="coerce")
    fights = fights.sort_values("event_date").reset_index(drop=True)

    agg = (
        rounds.groupby(["fight_id", "fighter_id"])
        .agg(
            r_knockdowns=("knockdowns", "sum"),
            r_strikes_succ=("strikes_succ", "sum"),
            r_strikes_att=("strikes_att", "sum"),
            r_head_succ=("head_strikes_succ", "sum"),
            r_body_succ=("body_strikes_succ", "sum"),
            r_leg_succ=("leg_strikes_succ", "sum"),
            r_distance_succ=("distance_strikes_succ", "sum"),
            r_clinch_succ=("clinch_strikes_succ", "sum"),
            r_ground_succ=("ground_strikes_succ", "sum"),
            r_total_succ=("total_strikes_succ", "sum"),
            r_td_succ=("takedown_succ", "sum"),
            r_td_att=("takedown_att", "sum"),
            r_sub_att=("submission_att", "sum"),
            r_reversals=("reversals", "sum"),
            r_ctrl_seconds=("ctrl_seconds", "sum"),
        )
        .reset_index()
    )

    def make_side(side, other, won_val):
        """Arma las filas de un lado (f1 o f2) con su resultado, visto desde su propia perspectiva."""
        df = fights[["fight_id", "event_date", side, other,
                     "fighter_1_won", "ko_win", "sub_win", "decision_win",
                     "total_fight_seconds"]].copy()
        df = df.rename(columns={side: "fighter_id", other: "opponent_id"})
        df["won"] = won_val(df["fighter_1_won"])
        df["ko_result"] = df["ko_win"] * df["won"]
        df["sub_result"] = df["sub_win"] * df["won"]
        df["dec_result"] = df["decision_win"] * df["won"]
        df["ko_loss"] = df["ko_win"] * (1 - df["won"])
        df["sub_loss"] = df["sub_win"] * (1 - df["won"])
        return df

    f1 = make_side("fighter_1", "fighter_2", lambda x: x)
    f2 = make_side("fighter_2", "fighter_1", lambda x: 1 - x)

    long_df = (
        pd.concat([f1, f2], ignore_index=True)
        .merge(agg, on=["fight_id", "fighter_id"], how="left")
        .sort_values("event_date")
        .reset_index(drop=True)
    )
    return long_df


def _hist_before(long_df, fighter_id, date):
    """Historial de un peleador estrictamente anterior a una fecha (sin leakage del resultado de la propia pelea).

    Args:
        long_df: DataFrame "long" de `build_long_df`.
        fighter_id: id del peleador.
        date: fecha de la pelea actual; se excluyen peleas en o despues de esta fecha.

    Returns:
        Subset de `long_df` con las peleas previas de ese peleador, ordenables por fecha.
    """
    grp = long_df[long_df["fighter_id"] == fighter_id]
    return grp[grp["event_date"] < date]


def _per_fighter_features(df, long_df, compute):
    """Motor generico para features "antes de la pelea": itera cada pelea y lado, calcula, mergea.

    Por cada fila de `df` y cada lado (f1/f2), le arma el historial pre-pelea
    (`_hist_before`) y llama a `compute(row, side, fid, hist, fight)` para que rellene
    las columnas `{side}_*` de esa fila. Al final mergea todas las filas nuevas de
    vuelta a `df` por `fight_id`.

    Args:
        df: DataFrame de peleas al que se le van a agregar columnas.
        long_df: DataFrame "long" de `build_long_df`, con el historial de cada peleador.
        compute: funcion `(row, side, fid, hist, fight) -> None` que muta `row` in-place
            agregando las columnas `{side}_*` correspondientes.

    Returns:
        `df` con las columnas nuevas mergeadas por `fight_id`.
    """
    # itera peleas y lados, arma una fila por pelea y la mergea por fight_id
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, fight["event_date"])
            compute(row, side, fid, hist, fight)
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def _nan_cols(row, side, cols):
    """Rellena con NaN un conjunto de columnas `{side}_{col}` (peleador debutante, sin historial).

    Args:
        row: dict de la fila en construccion (se muta in-place).
        side: "f1" o "f2".
        cols: nombres base de las columnas a poner en NaN.
    """
    for c in cols:
        row[f"{side}_{c}"] = np.nan


def _streak(hist):
    """Racha actual de un peleador a partir de su historial (positiva = wins seguidos, negativa = losses seguidos).

    Args:
        hist: historial de peleas previas (con columna "won" y "event_date"), como lo
            devuelve `_hist_before`.

    Returns:
        Entero: 0 si no hay historial, positivo/negativo segun la racha vigente
        (ultima pelea hacia atras, hasta que corte la racha).
    """
    if hist.empty:
        return 0
    results = hist.sort_values("event_date", ascending=False)["won"].tolist()
    streak = 1 if results[0] == 1 else -1
    for r in results[1:]:
        if (streak > 0 and r == 1) or (streak < 0 and r == 0):
            streak += 1 if r == 1 else -1
        else:
            break
    return streak


def add_age_at_fight(df):
    """Edad de cada peleador el dia de la pelea, en años (`{side}_age_at_fight`).

    Args:
        df: DataFrame con `f1_dob`/`f2_dob` y `event_date`.

    Returns:
        `df` con las columnas `f1_age_at_fight`/`f2_age_at_fight` agregadas.
    """
    for side in ["f1", "f2"]:
        dob = pd.to_datetime(df[f"{side}_dob"], errors="coerce")
        df[f"{side}_age_at_fight"] = ((df["event_date"] - dob).dt.days / 365.25).round(1)
    return df


def add_stance_dummies(df):
    """Dummies de stance (orthodox/southpaw/switch) por lado.

    Args:
        df: DataFrame con `f1_stance`/`f2_stance`.

    Returns:
        `df` con las columnas `{side}_orthodox`/`{side}_southpaw`/`{side}_switch` agregadas.
    """
    for side in ["f1", "f2"]:
        stance = df[f"{side}_stance"].str.lower().fillna("")
        df[f"{side}_orthodox"] = (stance == "orthodox").astype(int)
        df[f"{side}_southpaw"] = (stance == "southpaw").astype(int)
        df[f"{side}_switch"] = (stance == "switch").astype(int)
    return df


def add_physical_diff(df):
    """Diferencia f1 - f2 de altura, alcance y peso (`diff_height_cm`, `diff_reach_cm`, `diff_weight_lbs`).

    Args:
        df: DataFrame con `f1_/f2_height_cm`, `reach_cm`, `weight_lbs`.

    Returns:
        `df` con las columnas `diff_*` agregadas.
    """
    for col in ["height_cm", "reach_cm", "weight_lbs"]:
        df[f"diff_{col}"] = (
            pd.to_numeric(df[f"f1_{col}"], errors="coerce") -
            pd.to_numeric(df[f"f2_{col}"], errors="coerce")
        )
    return df


_DIVISION_LBS = {
    "strawweight": 115, "flyweight": 125, "bantamweight": 135, "featherweight": 145,
    "lightweight": 155, "welterweight": 170, "middleweight": 185,
    "light heavyweight": 205, "heavyweight": 265,
}


def _division_limit(name):
    """Limite en libras de una categoria de peso, a partir de su nombre.

    Args:
        name: nombre de la categoria (ej. "Women's Strawweight", cualquier texto que
            contenga el nombre de la division).

    Returns:
        El limite en libras (float), o NaN si no matchea ninguna division conocida.
        "light heavyweight" se chequea antes que "heavyweight" por el substring.
    """
    # limite en libras de la division; light heavyweight antes que heavyweight por el substring
    s = str(name).lower()
    for key in ["light heavyweight", "heavyweight", "welterweight", "middleweight",
                "featherweight", "bantamweight", "lightweight", "flyweight", "strawweight"]:
        if key in s:
            return _DIVISION_LBS[key]
    return np.nan


def add_frame_features(df, division_col="weight_class"):
    """Tamaño relativo a la division (z-score de altura/alcance): proxy de cuanto corta cada peleador.

    Calcula la media/desvio de altura y alcance por division (sobre ambos lados, todas
    las peleas) y expresa a cada peleador como z-score dentro de su categoria: alto o
    largo relativo a su division sugiere que camina con mas peso que el limite.

    Args:
        df: DataFrame con `f1_/f2_height_cm`, `reach_cm`, y `division_col`.
        division_col: columna con la categoria de peso.

    Returns:
        `df` con `{side}_frame_height_z`, `{side}_frame_reach_z` y `{side}_frame_z`
        (promedio de los dos) agregadas.

    Raises:
        KeyError: si `division_col` no existe en `df`.
    """
    # tamano del peleador relativo a su division: alto o largo para la categoria
    # aproxima cuanto walking weight carga arriba del limite, proxy del cut
    if division_col not in df.columns:
        raise KeyError(f"no existe '{division_col}', pasa division_col con el nombre real")
    recs = []
    for side in ["f1", "f2"]:
        sub = df[[division_col, f"{side}_height_cm", f"{side}_reach_cm"]].copy()
        sub.columns = ["division", "height_cm", "reach_cm"]
        recs.append(sub)
    pool = pd.concat(recs, ignore_index=True)
    pool["height_cm"] = pd.to_numeric(pool["height_cm"], errors="coerce")
    pool["reach_cm"] = pd.to_numeric(pool["reach_cm"], errors="coerce")
    ref = pool.groupby("division").agg(
        h_mean=("height_cm", "mean"), h_std=("height_cm", "std"),
        r_mean=("reach_cm", "mean"), r_std=("reach_cm", "std"),
    )
    ref["h_std"] = ref["h_std"].replace(0, np.nan)
    ref["r_std"] = ref["r_std"].replace(0, np.nan)
    for side in ["f1", "f2"]:
        div = df[division_col]
        h = pd.to_numeric(df[f"{side}_height_cm"], errors="coerce")
        r = pd.to_numeric(df[f"{side}_reach_cm"], errors="coerce")
        df[f"{side}_frame_height_z"] = (h - div.map(ref["h_mean"])) / div.map(ref["h_std"])
        df[f"{side}_frame_reach_z"] = (r - div.map(ref["r_mean"])) / div.map(ref["r_std"])
        df[f"{side}_frame_z"] = df[[f"{side}_frame_height_z", f"{side}_frame_reach_z"]].mean(axis=1)
    return df


def add_division_change(df, division_col="weight_class"):
    """Cambio de limite de division respecto a la pelea anterior de cada peleador, en libras.

    Negativo = bajo de categoria (cut mas grande), positivo = subio de categoria,
    NaN = debut (no hay pelea anterior con division conocida).

    Args:
        df: DataFrame con `fighter_1_id`/`fighter_2_id`, `event_date`, `fight_id` y `division_col`.
        division_col: columna con la categoria de peso.

    Returns:
        `df` con `f1_division_change`/`f2_division_change` agregadas.

    Raises:
        KeyError: si `division_col` no existe en `df`.
    """
    # cambio de limite de division respecto a la pelea anterior, en libras
    # negativo = bajo de categoria (cut mas grande), positivo = subio, nan = debut
    if division_col not in df.columns:
        raise KeyError(f"no existe '{division_col}', pasa division_col con el nombre real")
    order = df.sort_values(["event_date", "fight_id"])
    last = {}
    res = {}
    for _, row in order.iterrows():
        lim = _division_limit(row[division_col])
        pair = {}
        for side, fid in [("f1", row["fighter_1_id"]), ("f2", row["fighter_2_id"])]:
            prev = last.get(fid)
            pair[side] = lim - prev if (prev is not None and pd.notna(lim)) else np.nan
            if pd.notna(lim):
                last[fid] = lim
        res[row["fight_id"]] = pair
    df["f1_division_change"] = df["fight_id"].map(lambda x: res.get(x, {}).get("f1", np.nan))
    df["f2_division_change"] = df["fight_id"].map(lambda x: res.get(x, {}).get("f2", np.nan))
    return df


def add_record_features(df, long_df):
    """Record acumulado pre-pelea de cada lado: peleas/wins/losses y tasas por metodo de victoria/derrota.

    Args:
        df: DataFrame de peleas.
        long_df: DataFrame "long" de `build_long_df`.

    Returns:
        `df` con columnas `{side}_total_fights_before`, `wins_before`, `losses_before`,
        `win_rate_before`, `ko_win_rate`, `sub_win_rate`, `dec_win_rate`, `ko_loss_rate`,
        `sub_loss_rate` (NaN si el peleador debuta).
    """
    cols = ["total_fights_before", "wins_before", "losses_before", "win_rate_before",
            "ko_win_rate", "sub_win_rate", "dec_win_rate", "ko_loss_rate", "sub_loss_rate"]

    def compute(row, side, fid, hist, fight):
        if hist.empty:
            _nan_cols(row, side, cols)
            return
        row[f"{side}_total_fights_before"] = len(hist)
        row[f"{side}_wins_before"] = int(hist["won"].sum())
        row[f"{side}_losses_before"] = int((1 - hist["won"]).sum())
        row[f"{side}_win_rate_before"] = hist["won"].mean()
        row[f"{side}_ko_win_rate"] = hist["ko_result"].mean()
        row[f"{side}_sub_win_rate"] = hist["sub_result"].mean()
        row[f"{side}_dec_win_rate"] = hist["dec_result"].mean()
        row[f"{side}_ko_loss_rate"] = hist["ko_loss"].mean()
        row[f"{side}_sub_loss_rate"] = hist["sub_loss"].mean()

    return _per_fighter_features(df, long_df, compute)


def add_striking_features(df, long_df):
    """Metricas de striking pre-pelea: volumen, precision, distribucion por zona/rango, y absorbido.

    Args:
        df: DataFrame de peleas.
        long_df: DataFrame "long" de `build_long_df`.

    Returns:
        `df` con columnas `{side}_slpm`, `sapm`, `str_acc`, `kd_per_fight`,
        `head_str_ratio`, `body_str_ratio`, `leg_str_ratio`, `distance_str_ratio`,
        `clinch_str_ratio`, `ground_str_ratio`, `sig_str_share` (NaN si debuta).
    """
    cols = ["slpm", "sapm", "str_acc", "kd_per_fight",
            "head_str_ratio", "body_str_ratio", "leg_str_ratio",
            "distance_str_ratio", "clinch_str_ratio", "ground_str_ratio",
            "sig_str_share"]

    def compute(row, side, fid, hist, fight):
        if hist.empty:
            _nan_cols(row, side, cols)
            return
        date = fight["event_date"]
        fight_time = hist["total_fight_seconds"].sum()
        succ = hist["r_strikes_succ"].sum()
        att = hist["r_strikes_att"].sum()
        tot = hist["r_total_succ"].sum()
        row[f"{side}_slpm"] = succ / (fight_time / 60) if fight_time > 0 else np.nan
        row[f"{side}_str_acc"] = succ / att if att > 0 else np.nan
        row[f"{side}_kd_per_fight"] = hist["r_knockdowns"].mean()
        row[f"{side}_head_str_ratio"] = hist["r_head_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_body_str_ratio"] = hist["r_body_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_leg_str_ratio"] = hist["r_leg_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_distance_str_ratio"] = hist["r_distance_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_clinch_str_ratio"] = hist["r_clinch_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_ground_str_ratio"] = hist["r_ground_succ"].sum() / succ if succ > 0 else np.nan
        row[f"{side}_sig_str_share"] = succ / tot if tot > 0 else np.nan
        received = long_df[(long_df["opponent_id"] == fid) & (long_df["event_date"] < date)]
        row[f"{side}_sapm"] = received["r_strikes_succ"].sum() / (fight_time / 60) if fight_time > 0 and not received.empty else np.nan

    return _per_fighter_features(df, long_df, compute)


def add_grappling_features(df, long_df):
    """Metricas de grappling pre-pelea: takedowns, sumisiones, control y reversals.

    Args:
        df: DataFrame de peleas.
        long_df: DataFrame "long" de `build_long_df`.

    Returns:
        `df` con columnas `{side}_td_avg`, `td_acc`, `sub_avg`, `ctrl_sec_avg`,
        `reversals_avg` (NaN si el peleador debuta).
    """
    cols = ["td_avg", "td_acc", "sub_avg", "ctrl_sec_avg", "reversals_avg"]

    def compute(row, side, fid, hist, fight):
        if hist.empty:
            _nan_cols(row, side, cols)
            return
        fight_time = hist["total_fight_seconds"].sum()
        td_s = hist["r_td_succ"].sum()
        td_a = hist["r_td_att"].sum()
        row[f"{side}_td_avg"] = td_s / (fight_time / 60) if fight_time > 0 else np.nan
        row[f"{side}_td_acc"] = td_s / td_a if td_a > 0 else np.nan
        row[f"{side}_sub_avg"] = hist["r_sub_att"].mean()
        row[f"{side}_ctrl_sec_avg"] = hist["r_ctrl_seconds"].mean()
        row[f"{side}_reversals_avg"] = hist["r_reversals"].mean()

    return _per_fighter_features(df, long_df, compute)


def add_streak(df, long_df):
    """Racha actual de cada lado antes de la pelea (ver `_streak`).

    Args:
        df: DataFrame de peleas.
        long_df: DataFrame "long" de `build_long_df`.

    Returns:
        `df` con `{side}_current_streak` agregada.
    """
    def compute(row, side, fid, hist, fight):
        row[f"{side}_current_streak"] = _streak(hist)

    return _per_fighter_features(df, long_df, compute)


def add_days_since_last_fight(df, long_df):
    """Dias de inactividad desde la ultima pelea de cada lado.

    Args:
        df: DataFrame de peleas.
        long_df: DataFrame "long" de `build_long_df`.

    Returns:
        `df` con `{side}_days_since_last_fight` agregada (NaN si el peleador debuta).
    """
    def compute(row, side, fid, hist, fight):
        if hist.empty:
            row[f"{side}_days_since_last_fight"] = np.nan
            return
        last = hist["event_date"].max()
        row[f"{side}_days_since_last_fight"] = (fight["event_date"] - last).days if pd.notna(last) else np.nan

    return _per_fighter_features(df, long_df, compute)


def _rating_agg(rounds_df):
    """Agregacion pelea-peleador (golpes, takedowns, control, knockdowns) reusada por todos los outcomes de rating.

    Args:
        rounds_df: DataFrame de estadisticas por round.

    Returns:
        Dict `(fight_id, fighter_id) -> namedtuple` con los totales agregados de esa pelea.
    """
    # agregacion a nivel pelea-peleador usada por los outcomes de todos los ratings
    agg = rounds_df.groupby(["fight_id", "fighter_id"], as_index=False).agg(
        knockdowns=("knockdowns", "sum"),
        head_att=("head_strikes_att", "sum"),
        head_succ=("head_strikes_succ", "sum"),
        body_att=("body_strikes_att", "sum"),
        body_succ=("body_strikes_succ", "sum"),
        leg_att=("leg_strikes_att", "sum"),
        leg_succ=("leg_strikes_succ", "sum"),
        takedown_att=("takedown_att", "sum"),
        takedown_succ=("takedown_succ", "sum"),
        submission_att=("submission_att", "sum"),
        reversals=("reversals", "sum"),
        ctrl_seconds=("ctrl_seconds", "sum"),
    )
    return {(r.fight_id, r.fighter_id): r for r in agg.itertuples(index=False)}


def striking_offense_outcome(stats, fight_id, fighter_id, total_fight_seconds,
                             w_vol=0.55, w_acc=0.2, w_kd=0.25,
                             w_head=1.0, w_body=0.7, w_leg=0.5,
                             slpm_cap=7.0, kd_cap=2):
    """Produccion ofensiva de striking de un peleador en una pelea, en [0, 1].

    Combina volumen (golpes ponderados por zona, por minuto, capado), precision y
    knockdowns. Analoga a `grappling_outcome`; alimenta el cruce ataque-de-uno-contra-
    defensa-del-otro que usan los sistemas de rating (`add_ratings`).

    Args:
        stats: dict `(fight_id, fighter_id) -> stats` de `_rating_agg`.
        fight_id: id de la pelea.
        fighter_id: id del peleador.
        total_fight_seconds: duracion real de la pelea, en segundos.
        w_vol: peso del volumen en el score.
        w_acc: peso de la precision en el score.
        w_kd: peso de los knockdowns en el score.
        w_head: ponderacion de golpes a la cabeza dentro del volumen.
        w_body: ponderacion de golpes al cuerpo dentro del volumen.
        w_leg: ponderacion de golpes a la pierna dentro del volumen.
        slpm_cap: volumen (golpes ponderados por minuto) que satura el score a 1.0.
        kd_cap: cantidad de knockdowns que satura ese componente a 1.0.

    Returns:
        Score en [0, 1]; 0.0 si no hay stats o la pelea no tiene duracion valida.
    """
    # produccion ofensiva de golpes en [0,1], analoga a grappling_outcome
    # alimenta el cruce ataque de uno contra defensa del otro
    s = stats.get((fight_id, fighter_id))
    if s is None or not total_fight_seconds or total_fight_seconds <= 0:
        return 0.0
    minutes = total_fight_seconds / 60.0
    landed = w_head * s.head_succ + w_body * s.body_succ + w_leg * s.leg_succ
    att = s.head_att + s.body_att + s.leg_att
    succ = s.head_succ + s.body_succ + s.leg_succ
    vol = min((landed / minutes) / slpm_cap, 1.0) if minutes > 0 else 0.0
    acc = succ / att if att > 0 else 0.0
    kd = min(s.knockdowns / kd_cap, 1.0)
    return w_vol * vol + w_acc * acc + w_kd * kd


def grappling_outcome(stats, fight_id, fighter_id, total_fight_seconds,
                      w_ctrl=0.4, w_td=0.3, w_sub=0.15, w_rev=0.15,
                      td_cap=3, sub_cap=2, rev_cap=2):
    """Produccion de grappling de un peleador en una pelea, en [0, 1].

    Combina tiempo de control (fraccion de la pelea), takedowns, intentos de sumision
    y reversals, cada uno capado. Alimenta el cruce ataque-de-uno-contra-defensa-del-otro
    que usan los sistemas de rating (`add_ratings`).

    Args:
        stats: dict `(fight_id, fighter_id) -> stats` de `_rating_agg`.
        fight_id: id de la pelea.
        fighter_id: id del peleador.
        total_fight_seconds: duracion real de la pelea, en segundos.
        w_ctrl: peso del tiempo de control en el score.
        w_td: peso de los takedowns en el score.
        w_sub: peso de los intentos de sumision en el score.
        w_rev: peso de los reversals en el score.
        td_cap: cantidad de takedowns que satura ese componente a 1.0.
        sub_cap: cantidad de intentos de sumision que satura ese componente a 1.0.
        rev_cap: cantidad de reversals que satura ese componente a 1.0.

    Returns:
        Score en [0, 1]; 0.0 si no hay stats o la pelea no tiene duracion valida.
    """
    s = stats.get((fight_id, fighter_id))
    if s is None or not total_fight_seconds or total_fight_seconds <= 0:
        return 0.0
    ctrl_frac = min(s.ctrl_seconds / total_fight_seconds, 1.0)
    td_score = min(s.takedown_succ / td_cap, 1.0)
    sub_score = min(s.submission_att / sub_cap, 1.0)
    rev_score = min(s.reversals / rev_cap, 1.0)
    return w_ctrl * ctrl_frac + w_td * td_score + w_sub * sub_score + w_rev * rev_score


def _decay(r, base, years, rate):
    """Encoge un rating hacia su valor base de forma lineal por años de inactividad.

    Args:
        r: rating actual.
        base: rating base al que decae (ej. 1500).
        years: años transcurridos desde la ultima actualizacion.
        rate: fraccion de decaimiento por año.

    Returns:
        Rating decaido hacia `base` (sin cruzarlo).
    """
    # encoge el rating hacia base de forma lineal por anios sin pelear
    factor = max(0.0, 1.0 - rate * years)
    return base + (r - base) * factor


GLICKO_Q = np.log(10) / 400


def _glicko_g(rd):
    """Funcion g de Glicko: atenua el impacto de un rival segun su incertidumbre (rd).

    Args:
        rd: desviacion del rating (incertidumbre) del rival.

    Returns:
        Factor de atenuacion en (0, 1].
    """
    return 1.0 / np.sqrt(1.0 + 3.0 * GLICKO_Q ** 2 * rd ** 2 / np.pi ** 2)


def _glicko_expect(r, r_op, rd_op):
    """Probabilidad esperada de victoria de Glicko, dado el rival y su incertidumbre.

    Args:
        r: rating propio.
        r_op: rating del rival.
        rd_op: incertidumbre del rival.

    Returns:
        Probabilidad esperada en (0, 1).
    """
    return 1.0 / (1.0 + 10 ** (-_glicko_g(rd_op) * (r - r_op) / 400.0))


def _glicko_update(r, rd, r_op, rd_op, s):
    """Actualiza rating y rd (Glicko) tras un enfrentamiento con resultado `s` en [0, 1].

    Args:
        r: rating propio antes del enfrentamiento.
        rd: incertidumbre propia antes del enfrentamiento.
        r_op: rating del rival.
        rd_op: incertidumbre del rival.
        s: resultado observado (1 = victoria, 0 = derrota, valores intermedios para outcomes continuos).

    Returns:
        (new_r, new_rd): rating e incertidumbre actualizados.
    """
    # actualiza rating y rd tras un enfrentamiento con resultado s en [0,1]
    g = _glicko_g(rd_op)
    e = _glicko_expect(r, r_op, rd_op)
    d2 = 1.0 / (GLICKO_Q ** 2 * g ** 2 * e * (1.0 - e))
    denom = 1.0 / rd ** 2 + 1.0 / d2
    new_r = r + (GLICKO_Q / denom) * g * (s - e)
    new_rd = np.sqrt(1.0 / denom)
    return new_r, new_rd


def _glicko_inflate(rd, years, c=60.0, max_rd=350.0):
    """Infla la incertidumbre (rd) de Glicko por tiempo inactivo, hasta un tope.

    Args:
        rd: incertidumbre actual.
        years: años transcurridos desde la ultima pelea.
        c: constante de crecimiento de la incertidumbre por año.
        max_rd: incertidumbre maxima permitida.

    Returns:
        rd inflado, acotado a `max_rd`.
    """
    # la incertidumbre crece con el tiempo inactivo
    return min(np.sqrt(rd ** 2 + c ** 2 * years), max_rd)


GLICKO2_SCALE = 173.7178


def _g2_g(phi):
    """Analoga a `_glicko_g` pero en la escala interna de Glicko-2 (phi en vez de rd).

    Args:
        phi: incertidumbre del rival, en escala Glicko-2.

    Returns:
        Factor de atenuacion en (0, 1].
    """
    return 1.0 / np.sqrt(1.0 + 3.0 * phi ** 2 / np.pi ** 2)


def _g2_expect(mu, mu_op, phi_op):
    """Probabilidad esperada de victoria de Glicko-2, en la escala interna (mu/phi).

    Args:
        mu: rating propio, en escala Glicko-2.
        mu_op: rating del rival, en escala Glicko-2.
        phi_op: incertidumbre del rival, en escala Glicko-2.

    Returns:
        Probabilidad esperada en (0, 1).
    """
    return 1.0 / (1.0 + np.exp(-_g2_g(phi_op) * (mu - mu_op)))


def _g2_new_sigma(phi, sigma, v, delta, tau, tol=1e-6):
    """Resuelve la nueva volatilidad de Glicko-2 con el metodo de Illinois (paso 5 del paper original).

    Args:
        phi: incertidumbre propia antes del update, en escala Glicko-2.
        sigma: volatilidad propia antes del update.
        v: varianza estimada del resultado.
        delta: mejora estimada del rating.
        tau: constante del sistema que restringe el cambio de volatilidad.
        tol: tolerancia de convergencia del metodo iterativo.

    Returns:
        Nueva volatilidad (sigma).
    """
    # resuelve la volatilidad nueva con el metodo de Illinois, paso 5 del paper
    a = np.log(sigma ** 2)

    def f(x):
        ex = np.exp(x)
        num = ex * (delta ** 2 - phi ** 2 - v - ex)
        den = 2.0 * (phi ** 2 + v + ex) ** 2
        return num / den - (x - a) / tau ** 2

    A = a
    if delta ** 2 > phi ** 2 + v:
        B = np.log(delta ** 2 - phi ** 2 - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau

    fA = f(A)
    fB = f(B)
    while abs(B - A) > tol:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB < 0:
            A = B
            fA = fB
        else:
            fA = fA / 2.0
        B = C
        fB = fC
    return np.exp(A / 2.0)


def _g2_update(r, rd, sigma, r_op, rd_op, s, tau):
    """Un paso completo de Glicko-2 (rating, rd y volatilidad) contra un solo rival con resultado `s`.

    Args:
        r: rating propio, en escala original (~1500).
        rd: incertidumbre propia, en escala original.
        sigma: volatilidad propia.
        r_op: rating del rival, en escala original.
        rd_op: incertidumbre del rival, en escala original.
        s: resultado observado en [0, 1].
        tau: constante del sistema (ver `_g2_new_sigma`).

    Returns:
        (new_r, new_rd, new_sigma), todos en escala original salvo `new_sigma`.
    """
    # un paso de Glicko-2 contra un solo rival con resultado s en [0,1]
    mu = (r - 1500.0) / GLICKO2_SCALE
    phi = rd / GLICKO2_SCALE
    mu_op = (r_op - 1500.0) / GLICKO2_SCALE
    phi_op = rd_op / GLICKO2_SCALE

    g = _g2_g(phi_op)
    e = _g2_expect(mu, mu_op, phi_op)
    v = 1.0 / (g ** 2 * e * (1.0 - e))
    delta = v * g * (s - e)

    new_sigma = _g2_new_sigma(phi, sigma, v, delta, tau)
    phi_star = np.sqrt(phi ** 2 + new_sigma ** 2)
    new_phi = 1.0 / np.sqrt(1.0 / phi_star ** 2 + 1.0 / v)
    new_mu = mu + new_phi ** 2 * g * (s - e)

    return 1500.0 + GLICKO2_SCALE * new_mu, GLICKO2_SCALE * new_phi, new_sigma


def _g2_inflate(rd, sigma, years, max_rd=350.0):
    """Infla la incertidumbre (rd) de Glicko-2 por tiempo inactivo, usando periodos de un año.

    Args:
        rd: incertidumbre actual, en escala original.
        sigma: volatilidad propia.
        years: años transcurridos desde la ultima pelea.
        max_rd: incertidumbre maxima permitida, en escala original.

    Returns:
        rd inflado, en escala original, acotado a `max_rd`.
    """
    # phi crece por cada periodo inactivo, usamos periodos de un anio
    phi = rd / GLICKO2_SCALE
    phi = np.sqrt(phi ** 2 + sigma ** 2 * max(years, 0.0))
    return min(GLICKO2_SCALE * phi, max_rd)


def _endurance_stats(rounds_df):
    """Output por round (para medir decaimiento) y knockdowns propinados, por pelea-peleador.

    Args:
        rounds_df: DataFrame de estadisticas por round.

    Returns:
        Dict `(fight_id, fighter_id) -> lista ordenada de (round, output, knockdowns)`.
    """
    # por pelea-peleador: output por round (para decaimiento) y knockdowns propinados
    detail = {}
    for r in rounds_df.itertuples(index=False):
        key = (r.fight_id, r.fighter_id)
        succ = (r.head_strikes_succ or 0) + (r.body_strikes_succ or 0) + (r.leg_strikes_succ or 0)
        detail.setdefault(key, []).append((r.round, succ, r.knockdowns or 0))
    for key in detail:
        detail[key].sort()
    return detail


def _endurance_score(rounds_own, kd_suffered, finished, ko_loss, total_fight_seconds, num_rounds,
                     w_surv=0.35, w_ret=0.25, w_ko=0.25, w_kd=0.15):
    """Score de endurance de un peleador en una pelea: sobrevivio, sostuvo el ritmo, no lo noquearon, resistio knockdowns.

    Args:
        rounds_own: lista de `(round, output, knockdowns)` de ese peleador, ver `_endurance_stats`.
        kd_suffered: knockdowns sufridos por ese peleador en la pelea.
        finished: si la pelea termino antes de tiempo (KO/sumision) y este peleador perdio asi.
        ko_loss: si este peleador perdio por KO/TKO.
        total_fight_seconds: duracion real de la pelea, en segundos.
        num_rounds: cantidad de rounds programados para la pelea.
        w_surv: peso de la supervivencia (fraccion de la pelea programada que aguanto).
        w_ret: peso de la retencion de output (segunda mitad vs primera mitad de la pelea).
        w_ko: peso de no haber sido noqueado.
        w_kd: peso de resistir knockdowns sufridos.

    Returns:
        Score en [0, 1] (aproximadamente; no esta estrictamente acotado por el peso de cada componente).
    """
    scheduled = (num_rounds if num_rounds and num_rounds > 0 else 3) * 300.0

    if finished and total_fight_seconds and total_fight_seconds > 0:
        survival = min(total_fight_seconds / scheduled, 1.0)
    else:
        survival = 1.0

    if rounds_own and len(rounds_own) >= 2:
        outputs = [o for _, o, _ in rounds_own]
        half = len(outputs) // 2
        first = sum(outputs[:len(outputs) - half])
        second = sum(outputs[len(outputs) - half:])
        retention = second / (first + second) if first + second > 0 else 0.5
    else:
        retention = 0.5

    not_koed = 0.0 if ko_loss else 1.0
    kd_resist = max(0.0, 1.0 - kd_suffered / 2.0)

    return w_surv * survival + w_ret * retention + w_ko * not_koed + w_kd * kd_resist


def endurance_outcome(detail, row, a, b):
    """Share de endurance del peleador `a` frente a `b` en una pelea, en [0, 1] (0.5 = empate).

    Calcula el `_endurance_score` de cada uno (incluyendo quien fue noqueado/sometido y
    quien sufrio knockdowns) y devuelve la proporcion que le corresponde a `a`.

    Args:
        detail: dict de `_endurance_stats`.
        row: fila de la pelea (con fight_id, ko_win, sub_win, fighter_1_won,
            total_fight_seconds, num_rounds).
        a: id del peleador (numerador del share).
        b: id del rival.

    Returns:
        Share de `a` en [0, 1]; 0.5 si falta informacion de alguno de los dos.
    """
    fid = row["fight_id"]
    rounds_a = detail.get((fid, a))
    rounds_b = detail.get((fid, b))
    if rounds_a is None or rounds_b is None:
        return 0.5

    kd_suffered_a = sum(kd for _, _, kd in rounds_b)
    kd_suffered_b = sum(kd for _, _, kd in rounds_a)

    finish = bool(row["ko_win"]) or bool(row["sub_win"])
    a_won = row["fighter_1_won"] == 1
    ko_loss_a = bool(row["ko_win"]) and not a_won
    ko_loss_b = bool(row["ko_win"]) and a_won
    finished_a = finish and not a_won
    finished_b = finish and a_won

    score_a = _endurance_score(rounds_a, kd_suffered_a, finished_a, ko_loss_a, row["total_fight_seconds"], row["num_rounds"])
    score_b = _endurance_score(rounds_b, kd_suffered_b, finished_b, ko_loss_b, row["total_fight_seconds"], row["num_rounds"])
    total = score_a + score_b
    if total == 0:
        return 0.5
    return score_a / total


def _rating_system(system, k=32, base=1500.0, decay=0.0, base_rd=350.0,
                   base_sigma=0.06, tau=0.5, min_rd=30.0, c=60.0):
    """Encapsula init/inflado-por-inactividad/update de un sistema de rating (elo/glicko/glicko2).

    Devuelve un dict de funciones con una interfaz comun, para que `_compute_ratings`
    sea un unico motor de calculo independiente del sistema (elo/glicko/glicko2).

    Args:
        system: "elo", "glicko" o "glicko2".
        k: factor K de Elo (velocidad de ajuste).
        base: rating inicial de un peleador nuevo.
        decay: tasa de decaimiento hacia `base` por inactividad, solo para Elo (0 = sin decaimiento).
        base_rd: incertidumbre inicial (Glicko/Glicko2).
        base_sigma: volatilidad inicial (Glicko2).
        tau: constante del sistema Glicko2 (ver `_g2_new_sigma`).
        min_rd: incertidumbre minima permitida (Glicko/Glicko2).
        c: constante de inflado de incertidumbre por inactividad (Glicko).

    Returns:
        Dict con las claves "suffix" (sufijo de columna), "extras" (columnas extra
        ademas del rating, ej. "rd"/"vol"), "new" (estado inicial), "inflate" (por
        inactividad), "play" (update tras un enfrentamiento), "point" (rating puntual)
        y "vals" (columnas extra a partir del estado).

    Raises:
        ValueError: si `system` no es "elo", "glicko" o "glicko2".
    """
    # encapsula init, inflado por inactividad y update de cada sistema
    # asi el motor de calculo es uno solo para elo, glicko y glicko2
    if system == "elo":
        return {
            "suffix": "elo", "extras": [],
            "new": lambda: (base,),
            "inflate": lambda st, yrs: (_decay(st[0], base, yrs, decay),) if decay > 0 else st,
            "play": lambda st, opp, s: (st[0] + k * (s - 1.0 / (1.0 + 10 ** ((opp[0] - st[0]) / 400.0))),),
            "point": lambda st: st[0],
            "vals": lambda st: {},
        }
    if system == "glicko":
        return {
            "suffix": "glicko", "extras": ["rd"],
            "new": lambda: (base, base_rd),
            "inflate": lambda st, yrs: (st[0], max(_glicko_inflate(st[1], yrs, c), min_rd)),
            "play": lambda st, opp, s: _glicko_update(st[0], st[1], opp[0], opp[1], s),
            "point": lambda st: st[0],
            "vals": lambda st: {"rd": st[1]},
        }
    if system == "glicko2":
        return {
            "suffix": "glicko2", "extras": ["rd", "vol"],
            "new": lambda: (base, base_rd, base_sigma),
            "inflate": lambda st, yrs: (st[0], max(_g2_inflate(st[1], st[2], yrs), min_rd), st[2]),
            "play": lambda st, opp, s: _g2_update(st[0], st[1], st[2], opp[0], opp[1], s, tau),
            "point": lambda st: st[0],
            "vals": lambda st: {"rd": st[1], "vol": st[2]},
        }
    raise ValueError("Sistema desconocido")


def _matchup_dim(name, outcome):
    """Dimension de rating tipo "matchup": ataque de uno contra defensa del otro (ej. striking, grappling).

    Args:
        name: nombre de la dimension (ej. "striking").
        outcome: funcion `(row, a, b) -> (outcome_a, outcome_b)` en [0, 1] cada uno.

    Returns:
        Dict que describe la dimension, para pasarle a `_compute_ratings`.
    """
    # ataque de uno contra defensa del otro; outcome devuelve (off_a, off_b) en [0,1]
    return {"name": name, "kind": "matchup", "outcome": outcome}


def _versus_dim(name, outcome):
    """Dimension de rating tipo "versus": cabeza a cabeza, un unico rating por peleador (ej. endurance).

    Args:
        name: nombre de la dimension (ej. "endurance").
        outcome: funcion `(row, a, b) -> share_a` en [0, 1] (share de `a` sobre el total).

    Returns:
        Dict que describe la dimension, para pasarle a `_compute_ratings`.
    """
    # cabeza a cabeza; outcome devuelve el share de a en [0,1]
    return {"name": name, "kind": "versus", "outcome": outcome}


def _compute_ratings(df, dims, sys):
    """Motor que corre un sistema de rating (elo/glicko/glicko2) pelea a pelea sobre una o mas dimensiones.

    Recorre el dataset ordenado por fecha; para cada pelea, registra el rating
    pre-pelea de ambos lados en cada dimension (con inflado por inactividad) y despues
    actualiza los ratings con el resultado observado. Las dimensiones "matchup" llevan
    rating de ofensiva y defensiva separados (ataque de uno vs defensa del otro); las
    "versus" llevan un unico rating cabeza a cabeza.

    Args:
        df: DataFrame de peleas, con `fighter_1_id`, `fighter_2_id`, `event_date`, `fight_id`.
        dims: lista de dimensiones (`_matchup_dim`/`_versus_dim`).
        sys: dict de funciones de `_rating_system`.

    Returns:
        `df` con las columnas de rating (y sus extras, ej. `_rd`/`_vol`) agregadas por
        lado y dimension, con el sufijo del sistema.
    """
    suffix = sys["suffix"]
    extras = sys["extras"]
    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)
    last_date = {}
    out = {}

    def col(side, name, role):
        base = f"{role}_{name}" if role else name
        return f"{side}_{base}_{suffix}"

    for d in dims:
        d["roles"] = ["off", "def"] if d["kind"] == "matchup" else [""]
        d["store"] = {role: {} for role in d["roles"]}
        for role in d["roles"]:
            for side in ["f1", "f2"]:
                out[col(side, d["name"], role)] = np.empty(n)
                for ex in extras:
                    out[f"{col(side, d['name'], role)}_{ex}"] = np.empty(n)

    def pre(store, fid, date):
        st = store.get(fid) or sys["new"]()
        years = (date - last_date[fid]).days / 365.25 if fid in last_date and pd.notna(date) else 0.0
        return sys["inflate"](st, years)

    def record(side, name, role, i, st):
        out[col(side, name, role)][i] = sys["point"](st)
        for ex, v in sys["vals"](st).items():
            out[f"{col(side, name, role)}_{ex}"][i] = v

    for i in range(n):
        row = df.iloc[i]
        a = row["fighter_1_id"]
        b = row["fighter_2_id"]
        date = row["event_date"]
        for d in dims:
            name = d["name"]
            if d["kind"] == "matchup":
                a_off = pre(d["store"]["off"], a, date)
                a_def = pre(d["store"]["def"], a, date)
                b_off = pre(d["store"]["off"], b, date)
                b_def = pre(d["store"]["def"], b, date)
                record("f1", name, "off", i, a_off)
                record("f1", name, "def", i, a_def)
                record("f2", name, "off", i, b_off)
                record("f2", name, "def", i, b_def)
                oa, ob = d["outcome"](row, a, b)
                d["store"]["off"][a] = sys["play"](a_off, b_def, oa)
                d["store"]["def"][b] = sys["play"](b_def, a_off, 1.0 - oa)
                d["store"]["off"][b] = sys["play"](b_off, a_def, ob)
                d["store"]["def"][a] = sys["play"](a_def, b_off, 1.0 - ob)
            else:
                a_st = pre(d["store"][""], a, date)
                b_st = pre(d["store"][""], b, date)
                record("f1", name, "", i, a_st)
                record("f2", name, "", i, b_st)
                sa = d["outcome"](row, a, b)
                d["store"][""][a] = sys["play"](a_st, b_st, sa)
                d["store"][""][b] = sys["play"](b_st, a_st, 1.0 - sa)
        last_date[a] = date
        last_date[b] = date

    for name, arr in out.items():
        df[name] = arr
    return df


def add_ratings(df, rounds_df, system):
    """Agrega striking off/def, grappling off/def y endurance de un sistema de rating, en una sola pasada.

    Args:
        df: DataFrame de peleas.
        rounds_df: DataFrame de estadisticas por round.
        system: "elo", "glicko" o "glicko2".

    Returns:
        `df` con las columnas de rating de las 3 dimensiones agregadas (ver `_compute_ratings`).

    Raises:
        ValueError: si `system` no es "elo", "glicko" o "glicko2".
    """
    # striking off/def, grappling off/def y endurance de un sistema en una sola pasada
    if system not in ("elo", "glicko", "glicko2"):
        raise ValueError("Sistema desconocido")
    stats = _rating_agg(rounds_df)
    detail = _endurance_stats(rounds_df)
    dims = [
        _matchup_dim("striking", lambda row, a, b: (
            striking_offense_outcome(stats, row["fight_id"], a, row["total_fight_seconds"]),
            striking_offense_outcome(stats, row["fight_id"], b, row["total_fight_seconds"]),
        )),
        _matchup_dim("grappling", lambda row, a, b: (
            grappling_outcome(stats, row["fight_id"], a, row["total_fight_seconds"]),
            grappling_outcome(stats, row["fight_id"], b, row["total_fight_seconds"]),
        )),
        _versus_dim("endurance", lambda row, a, b: endurance_outcome(detail, row, a, b)),
    ]
    return _compute_ratings(df, dims, _rating_system(system))


def add_all_ratings(df, rounds_df, systems=("elo", "glicko", "glicko2")):
    """Corre `add_ratings` para varios sistemas seguidos.

    Args:
        df: DataFrame de peleas.
        rounds_df: DataFrame de estadisticas por round.
        systems: sistemas de rating a calcular, en orden.

    Returns:
        `df` con las columnas de rating de todos los sistemas agregadas.
    """
    for system in systems:
        df = add_ratings(df, rounds_df, system)
    return df


def rating_cols(df, system):
    """Columnas (f1, f2 y diff) que pertenecen a un sistema de rating dado.

    Args:
        df: DataFrame con columnas ya generadas por `add_ratings`/`add_all_ratings`.
        system: "elo", "glicko" o "glicko2".

    Returns:
        Lista de nombres de columna de ese sistema.

    Raises:
        ValueError: si `system` no es "elo", "glicko" o "glicko2".
    """
    # todas las columnas (f1, f2 y diff) que pertenecen a un sistema de rating
    if system == "elo":
        return [c for c in df.columns if "_elo" in c]
    if system == "glicko":
        return [c for c in df.columns if "glicko" in c and "glicko2" not in c]
    if system == "glicko2":
        return [c for c in df.columns if "glicko2" in c]
    raise ValueError("Sistema desconocido")


def _norm_name(s):
    """Normaliza un nombre para matching: minusculas, sin acentos, solo letras.

    Args:
        s: nombre a normalizar.

    Returns:
        String normalizado (solo caracteres alfabeticos en minuscula).
    """
    s = str(s).lower().strip()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return "".join(ch for ch in s if ch.isalpha())


def add_odds_features(df, odds):
    """Pega las cuotas de mercado a cada pelea (por fighter_id) y arma la probabilidad de mercado de-viggeada.

    Solo se usa fuera del desarrollo del modelo (Regla 4 del proyecto: las cuotas nunca
    entran al modelo predictivo, se usan aparte para el analisis de apuestas).

    Args:
        df: DataFrame de peleas, con `fight_id`, `fighter_1_id`, `fighter_2_id`.
        odds: DataFrame de cuotas, con `fight_id`, `fighter_id`, `implied_prob_open`,
            `implied_prob_close_mid`.

    Returns:
        `df` con `{side}_implied_prob_open`, `{side}_implied_prob_close` (probabilidad
        implicita cruda, con el vig de la casa) y `{side}_market_prob_open`,
        `{side}_market_prob_close` (normalizadas para que f1 + f2 = 1) agregadas.
    """
    cols = ["fight_id", "fighter_id", "implied_prob_open", "implied_prob_close_mid"]
    odds = odds[cols].drop_duplicates(["fight_id", "fighter_id"])

    for side, fid_col in [("f1", "fighter_1_id"), ("f2", "fighter_2_id")]:
        side_odds = odds.rename(columns={
            "fighter_id": fid_col,
            "implied_prob_open": f"{side}_implied_prob_open",
            "implied_prob_close_mid": f"{side}_implied_prob_close",
        })
        df = df.merge(side_odds, on=["fight_id", fid_col], how="left")

    # las probabilidades implicitas crudas suman mas de 1 por el vig de la casa
    # normalizamos para que f1 + f2 = 1, eso da la probabilidad de mercado limpia
    for kind in ["open", "close"]:
        p1 = df[f"f1_implied_prob_{kind}"]
        p2 = df[f"f2_implied_prob_{kind}"]
        total = p1 + p2
        df[f"f1_market_prob_{kind}"] = p1 / total
        df[f"f2_market_prob_{kind}"] = p2 / total

    return df


def add_diffs(df, features=None):
    """Arma `diff_X = f1_X - f2_X` para cada par de columnas `f1_X`/`f2_X`.

    Args:
        df: DataFrame con columnas `f1_*`/`f2_*`.
        features: lista de nombres base (sin el prefijo `f1_`/`f2_`) a diferenciar; si
            es None, se auto-detectan todas las `f1_*` que tengan su par `f2_*`, salvo
            "name", "dob" y "stance".

    Returns:
        `df` con las columnas `diff_*` agregadas (solo para los pares que efectivamente
        existen en `df`).
    """
    skip = ["name", "dob", "stance"]
    if features is None:
        features = [c.replace("f1_", "") for c in df.columns
                    if c.startswith("f1_") and c.replace("f1_", "") not in skip]
    for feat in features:
        c1, c2 = f"f1_{feat}", f"f2_{feat}"
        if c1 in df.columns and c2 in df.columns:
            df[f"diff_{feat}"] = (
                pd.to_numeric(df[c1], errors="coerce") -
                pd.to_numeric(df[c2], errors="coerce")
            )
    return df


def add_matchup_features(df):
    """Interacciones ataque-de-uno-contra-defensa-del-otro que los diffs simples no capturan.

    Se nombran con prefijo `f1_`/`f2_` para que `add_diffs` y `balance_dataset`
    (intercambio de esquina) las traten como cualquier otro par.

    Args:
        df: DataFrame con las columnas de striking/grappling/rating ya calculadas.

    Returns:
        `df` con las columnas creadas agregadas (imprime cuales se crearon):
        `{side}_exp_strikes` (volumen esperado: lo que uno tira contra lo que el otro
        absorbe), `{side}_exp_td` (takedowns esperados: ofensiva contra defensa del
        rival) y `{side}_grap_matchup` (ataque de grappling de uno contra defensa de
        grappling del otro, con el primer sistema de rating disponible).
    """
    # interacciones ofensiva de uno contra defensa del otro, que los diffs no capturan
    # se nombran f1_/f2_ para que add_diffs y el augment las traten como cualquier par
    created = []

    def norm(col):
        s = df[col]
        return s / 100.0 if s.max() > 1.5 else s

    if "f1_slpm" in df.columns and "f1_sapm" in df.columns:
        # volumen esperado de golpes: lo que uno tira contra lo que el otro absorbe
        df["f1_exp_strikes"] = (df["f1_slpm"] + df["f2_sapm"]) / 2
        df["f2_exp_strikes"] = (df["f2_slpm"] + df["f1_sapm"]) / 2
        created += ["f1_exp_strikes", "f2_exp_strikes"]

    if "f1_td_avg" in df.columns and "f1_td_def" in df.columns:
        # takedowns esperados: ofensiva de takedowns contra la defensa del rival
        df["f1_exp_td"] = df["f1_td_avg"] * (1 - norm("f2_td_def"))
        df["f2_exp_td"] = df["f2_td_avg"] * (1 - norm("f1_td_def"))
        created += ["f1_exp_td", "f2_exp_td"]

    # cruce de ratings: ataque de grappling de uno contra defensa de grappling del otro
    # usa un solo sistema de rating para no duplicar senal
    for rating in ["glicko", "glicko2", "elo"]:
        f1_off = f"f1_off_grappling_{rating}"
        f1_def = f"f1_def_grappling_{rating}"
        if f1_off in df.columns and f1_def in df.columns:
            df[f"f1_grap_matchup"] = df[f1_off] - df[f"f2_def_grappling_{rating}"]
            df[f"f2_grap_matchup"] = df[f"f2_off_grappling_{rating}"] - df[f1_def]
            created += ["f1_grap_matchup", "f2_grap_matchup"]
            break

    print(f"add_matchup_features: {len(created)} columnas creadas: {created}")
    return df


def drop_redundant_raw(df, drop_weight_class=True, drop_odds=True):
    """Elimina los pares crudos `f1_X`/`f2_X` cuyo `diff_X` ya existe (representacion "diff-only").

    Se conservan las columnas con informacion de nivel absoluto que un diff no captura:
    experiencia total, incertidumbre (`_rd`), volatilidad (`_vol`), matchups, frame y
    cambio de division.

    Args:
        df: DataFrame con columnas `f1_*`/`f2_*`/`diff_*`.
        drop_weight_class: si True, elimina los dummies `weight_class_*`.
        drop_odds: si True, elimina todas las columnas de cuotas (`implied_prob`/`market_prob`).

    Returns:
        `df` sin las columnas crudas redundantes (imprime cuantas se eliminaron y
        cuantas columnas de odds quedan).
    """
    # elimina los pares f1_/f2_ cuyo diff ya existe, el diff captura la comparacion.
    # se conservan las columnas con info de nivel absoluto: experiencia total,
    # incertidumbre (_rd), volatilidad (_vol), matchups, frame y cambio de division.
    # este notebook no tiene betting, asi que tira todas las odds y los dummies de peso.
    keep = ("total_fights_before", "_rd", "_vol",
            "exp_strikes", "exp_td", "grap_matchup", "frame", "division_change")
    drop = []
    for col in df.columns:
        if not col.startswith("diff_"):
            continue
        base = col[5:]
        if any(k in base for k in keep):
            continue
        for raw in (f"f1_{base}", f"f2_{base}"):
            if raw in df.columns:
                drop.append(raw)
    if drop_odds:
        drop += [c for c in df.columns if "implied_prob" in c or "market_prob" in c]
    if drop_weight_class:
        drop += [c for c in df.columns if c.startswith("weight_class_")]
    drop = sorted(set(drop) & set(df.columns))
    odds_restantes = sum(("implied_prob" in c or "market_prob" in c)
                         for c in df.columns if c not in drop)
    print(f"drop_redundant_raw: {len(drop)} columnas eliminadas")
    print(f"odds restantes: {odds_restantes}")
    return df.drop(columns=drop)

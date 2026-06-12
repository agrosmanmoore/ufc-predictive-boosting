import unicodedata

import numpy as np
import pandas as pd


def build_long_df(fights, rounds, dataset):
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
    grp = long_df[long_df["fighter_id"] == fighter_id]
    return grp[grp["event_date"] < date]


def _per_fighter_features(df, long_df, compute):
    # itera peleas y lados, arma una fila por pelea y la mergea por fight_id
    # compute recibe (row, side, fid, hist, fight) y escribe en row las features del lado
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, fight["event_date"])
            compute(row, side, fid, hist, fight)
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def _nan_cols(row, side, cols):
    for c in cols:
        row[f"{side}_{c}"] = np.nan


def _streak(hist):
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
    for side in ["f1", "f2"]:
        dob = pd.to_datetime(df[f"{side}_dob"], errors="coerce")
        df[f"{side}_age_at_fight"] = ((df["event_date"] - dob).dt.days / 365.25).round(1)
    return df


def add_stance_dummies(df):
    for side in ["f1", "f2"]:
        stance = df[f"{side}_stance"].str.lower().fillna("")
        df[f"{side}_orthodox"] = (stance == "orthodox").astype(int)
        df[f"{side}_southpaw"] = (stance == "southpaw").astype(int)
        df[f"{side}_switch"] = (stance == "switch").astype(int)
    return df


def add_physical_diff(df):
    for col in ["height_cm", "reach_cm", "weight_lbs"]:
        df[f"diff_{col}"] = (
            pd.to_numeric(df[f"f1_{col}"], errors="coerce") -
            pd.to_numeric(df[f"f2_{col}"], errors="coerce")
        )
    return df


def add_record_features(df, long_df):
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
    def compute(row, side, fid, hist, fight):
        row[f"{side}_current_streak"] = _streak(hist)

    return _per_fighter_features(df, long_df, compute)


def add_days_since_last_fight(df, long_df):
    def compute(row, side, fid, hist, fight):
        if hist.empty:
            row[f"{side}_days_since_last_fight"] = np.nan
            return
        last = hist["event_date"].max()
        row[f"{side}_days_since_last_fight"] = (fight["event_date"] - last).days if pd.notna(last) else np.nan

    return _per_fighter_features(df, long_df, compute)


def _rating_agg(rounds_df):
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


def striking_outcome(stats, fight_id, a_id, b_id, kd_weight=20, w_head=1.0, w_body=0.7, w_leg=0.5, acc_floor=0.5):
    sa = stats.get((fight_id, a_id))
    sb = stats.get((fight_id, b_id))
    if sa is None or sb is None:
        return 0.5
    score_a = _strike_score(sa, kd_weight, w_head, w_body, w_leg, acc_floor)
    score_b = _strike_score(sb, kd_weight, w_head, w_body, w_leg, acc_floor)
    total = score_a + score_b
    if total == 0:
        return 0.5
    return score_a / total


def _strike_score(s, kd_weight, w_head, w_body, w_leg, acc_floor):
    # danio por golpes significativos conectados, ponderado por zona
    landed = w_head * s.head_succ + w_body * s.body_succ + w_leg * s.leg_succ
    att = s.head_att + s.body_att + s.leg_att
    succ = s.head_succ + s.body_succ + s.leg_succ
    # accuracy modula entre acc_floor y 1, no anula el volumen del que presiona
    acc = succ / att if att > 0 else 0.0
    factor = acc_floor + (1 - acc_floor) * acc
    return landed * factor + kd_weight * s.knockdowns


def grappling_outcome(stats, fight_id, fighter_id, total_fight_seconds, w_ctrl=0.4, w_td=0.3, w_sub=0.15, w_rev=0.15, td_cap=3, sub_cap=2, rev_cap=2):
    s = stats.get((fight_id, fighter_id))
    if s is None or not total_fight_seconds or total_fight_seconds <= 0:
        return 0.0
    ctrl_frac = min(s.ctrl_seconds / total_fight_seconds, 1.0)
    td_score = min(s.takedown_succ / td_cap, 1.0)
    sub_score = min(s.submission_att / sub_cap, 1.0)
    rev_score = min(s.reversals / rev_cap, 1.0)
    return w_ctrl * ctrl_frac + w_td * td_score + w_sub * sub_score + w_rev * rev_score


def _decay(r, base, years, rate):
    # encoge el rating hacia base de forma lineal por anios sin pelear
    factor = max(0.0, 1.0 - rate * years)
    return base + (r - base) * factor


def calculate_elo(df, rounds_df, type, k=32, base=1500, decay=0.0):
    if type not in ["striking", "grappling"]:
        raise ValueError("Tipo de ELO desconocido")

    stats = _rating_agg(rounds_df)
    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)
    last_date = {}

    def _years_since(fid, date):
        if fid not in last_date or pd.isna(date):
            return 0.0
        return (date - last_date[fid]).days / 365.25

    if type == "striking":
        rating = {}
        f1_pre = np.empty(n)
        f2_pre = np.empty(n)
        for i in range(n):
            row = df.iloc[i]
            a = row["fighter_1_id"]
            b = row["fighter_2_id"]
            date = row["event_date"]
            ra = rating.get(a, base)
            rb = rating.get(b, base)
            if decay > 0:
                ra = _decay(ra, base, _years_since(a, date), decay)
                rb = _decay(rb, base, _years_since(b, date), decay)
            f1_pre[i] = ra
            f2_pre[i] = rb

            sa = striking_outcome(stats, row["fight_id"], a, b)
            ea = 1 / (1 + 10 ** ((rb - ra) / 400))
            rating[a] = ra + k * (sa - ea)
            rating[b] = rb + k * ((1 - sa) - (1 - ea))
            last_date[a] = date
            last_date[b] = date

        df["f1_striking_elo"] = f1_pre
        df["f2_striking_elo"] = f2_pre
        return df

    off = {}
    dfn = {}
    f1_off_pre = np.empty(n)
    f2_off_pre = np.empty(n)
    f1_def_pre = np.empty(n)
    f2_def_pre = np.empty(n)
    for i in range(n):
        row = df.iloc[i]
        a = row["fighter_1_id"]
        b = row["fighter_2_id"]
        date = row["event_date"]
        a_off = off.get(a, base)
        b_off = off.get(b, base)
        a_def = dfn.get(a, base)
        b_def = dfn.get(b, base)
        if decay > 0:
            ya = _years_since(a, date)
            yb = _years_since(b, date)
            a_off = _decay(a_off, base, ya, decay)
            a_def = _decay(a_def, base, ya, decay)
            b_off = _decay(b_off, base, yb, decay)
            b_def = _decay(b_def, base, yb, decay)
        f1_off_pre[i] = a_off
        f2_off_pre[i] = b_off
        f1_def_pre[i] = a_def
        f2_def_pre[i] = b_def

        ga = grappling_outcome(stats, row["fight_id"], a, row["total_fight_seconds"])
        gb = grappling_outcome(stats, row["fight_id"], b, row["total_fight_seconds"])

        ea = 1 / (1 + 10 ** ((b_def - a_off) / 400))
        off[a] = a_off + k * (ga - ea)
        dfn[b] = b_def + k * (ea - ga)
        eb = 1 / (1 + 10 ** ((a_def - b_off) / 400))
        off[b] = b_off + k * (gb - eb)
        dfn[a] = a_def + k * (eb - gb)
        last_date[a] = date
        last_date[b] = date

    df["f1_off_grappling_elo"] = f1_off_pre
    df["f2_off_grappling_elo"] = f2_off_pre
    df["f1_def_grappling_elo"] = f1_def_pre
    df["f2_def_grappling_elo"] = f2_def_pre
    return df


GLICKO_Q = np.log(10) / 400


def _glicko_g(rd):
    return 1.0 / np.sqrt(1.0 + 3.0 * GLICKO_Q ** 2 * rd ** 2 / np.pi ** 2)


def _glicko_expect(r, r_op, rd_op):
    return 1.0 / (1.0 + 10 ** (-_glicko_g(rd_op) * (r - r_op) / 400.0))


def _glicko_update(r, rd, r_op, rd_op, s):
    # actualiza rating y rd tras un enfrentamiento con resultado s en [0,1]
    g = _glicko_g(rd_op)
    e = _glicko_expect(r, r_op, rd_op)
    d2 = 1.0 / (GLICKO_Q ** 2 * g ** 2 * e * (1.0 - e))
    denom = 1.0 / rd ** 2 + 1.0 / d2
    new_r = r + (GLICKO_Q / denom) * g * (s - e)
    new_rd = np.sqrt(1.0 / denom)
    return new_r, new_rd


def _glicko_inflate(rd, years, c=60.0, max_rd=350.0):
    # la incertidumbre crece con el tiempo inactivo
    return min(np.sqrt(rd ** 2 + c ** 2 * years), max_rd)


def calculate_glicko(df, rounds_df, type, base=1500.0, base_rd=350.0, min_rd=30.0, c=60.0):
    if type not in ["striking", "grappling"]:
        raise ValueError("Tipo de Glicko desconocido")

    stats = _rating_agg(rounds_df)
    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)
    last_date = {}

    def _inflated(d, fid, date):
        r, rd = d.get(fid, (base, base_rd))
        if fid in last_date and pd.notna(date):
            years = (date - last_date[fid]).days / 365.25
            rd = _glicko_inflate(rd, years, c)
        return r, max(rd, min_rd)

    if type == "striking":
        state = {}
        cols = {name: np.empty(n) for name in ["f1_r", "f2_r", "f1_rd", "f2_rd"]}
        for i in range(n):
            row = df.iloc[i]
            a = row["fighter_1_id"]
            b = row["fighter_2_id"]
            date = row["event_date"]
            ra, rda = _inflated(state, a, date)
            rb, rdb = _inflated(state, b, date)
            cols["f1_r"][i] = ra
            cols["f2_r"][i] = rb
            cols["f1_rd"][i] = rda
            cols["f2_rd"][i] = rdb

            sa = striking_outcome(stats, row["fight_id"], a, b)
            state[a] = _glicko_update(ra, rda, rb, rdb, sa)
            state[b] = _glicko_update(rb, rdb, ra, rda, 1.0 - sa)
            last_date[a] = date
            last_date[b] = date

        df["f1_striking_glicko"] = cols["f1_r"]
        df["f2_striking_glicko"] = cols["f2_r"]
        df["f1_striking_glicko_rd"] = cols["f1_rd"]
        df["f2_striking_glicko_rd"] = cols["f2_rd"]
        return df

    off = {}
    dfn = {}
    names = ["f1_off_r", "f2_off_r", "f1_off_rd", "f2_off_rd",
             "f1_def_r", "f2_def_r", "f1_def_rd", "f2_def_rd"]
    cols = {name: np.empty(n) for name in names}
    for i in range(n):
        row = df.iloc[i]
        a = row["fighter_1_id"]
        b = row["fighter_2_id"]
        date = row["event_date"]
        a_off, a_off_rd = _inflated(off, a, date)
        b_off, b_off_rd = _inflated(off, b, date)
        a_def, a_def_rd = _inflated(dfn, a, date)
        b_def, b_def_rd = _inflated(dfn, b, date)
        cols["f1_off_r"][i] = a_off
        cols["f2_off_r"][i] = b_off
        cols["f1_off_rd"][i] = a_off_rd
        cols["f2_off_rd"][i] = b_off_rd
        cols["f1_def_r"][i] = a_def
        cols["f2_def_r"][i] = b_def
        cols["f1_def_rd"][i] = a_def_rd
        cols["f2_def_rd"][i] = b_def_rd

        ga = grappling_outcome(stats, row["fight_id"], a, row["total_fight_seconds"])
        gb = grappling_outcome(stats, row["fight_id"], b, row["total_fight_seconds"])

        # el ataque de A se mide contra la defensa de B y viceversa
        off[a] = _glicko_update(a_off, a_off_rd, b_def, b_def_rd, ga)
        dfn[b] = _glicko_update(b_def, b_def_rd, a_off, a_off_rd, 1.0 - ga)
        off[b] = _glicko_update(b_off, b_off_rd, a_def, a_def_rd, gb)
        dfn[a] = _glicko_update(a_def, a_def_rd, b_off, b_off_rd, 1.0 - gb)
        last_date[a] = date
        last_date[b] = date

    df["f1_off_grappling_glicko"] = cols["f1_off_r"]
    df["f2_off_grappling_glicko"] = cols["f2_off_r"]
    df["f1_off_grappling_glicko_rd"] = cols["f1_off_rd"]
    df["f2_off_grappling_glicko_rd"] = cols["f2_off_rd"]
    df["f1_def_grappling_glicko"] = cols["f1_def_r"]
    df["f2_def_grappling_glicko"] = cols["f2_def_r"]
    df["f1_def_grappling_glicko_rd"] = cols["f1_def_rd"]
    df["f2_def_grappling_glicko_rd"] = cols["f2_def_rd"]
    return df


GLICKO2_SCALE = 173.7178


def _g2_g(phi):
    return 1.0 / np.sqrt(1.0 + 3.0 * phi ** 2 / np.pi ** 2)


def _g2_expect(mu, mu_op, phi_op):
    return 1.0 / (1.0 + np.exp(-_g2_g(phi_op) * (mu - mu_op)))


def _g2_new_sigma(phi, sigma, v, delta, tau, tol=1e-6):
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
    # phi crece por cada periodo inactivo, usamos periodos de un anio
    phi = rd / GLICKO2_SCALE
    phi = np.sqrt(phi ** 2 + sigma ** 2 * max(years, 0.0))
    return min(GLICKO2_SCALE * phi, max_rd)


def calculate_glicko2(df, rounds_df, type, base=1500.0, base_rd=350.0, base_sigma=0.06, tau=0.5, min_rd=30.0):
    if type not in ["striking", "grappling"]:
        raise ValueError("Tipo de Glicko desconocido")

    stats = _rating_agg(rounds_df)
    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)
    last_date = {}

    def _inflated(state, fid, date):
        r, rd, sg = state.get(fid, (base, base_rd, base_sigma))
        if fid in last_date and pd.notna(date):
            years = (date - last_date[fid]).days / 365.25
            rd = _g2_inflate(rd, sg, years)
        return r, max(rd, min_rd), sg

    if type == "striking":
        state = {}
        cols = {name: np.empty(n) for name in ["f1_r", "f2_r", "f1_rd", "f2_rd", "f1_sg", "f2_sg"]}
        for i in range(n):
            row = df.iloc[i]
            a = row["fighter_1_id"]
            b = row["fighter_2_id"]
            date = row["event_date"]
            ra, rda, sga = _inflated(state, a, date)
            rb, rdb, sgb = _inflated(state, b, date)
            cols["f1_r"][i] = ra
            cols["f2_r"][i] = rb
            cols["f1_rd"][i] = rda
            cols["f2_rd"][i] = rdb
            cols["f1_sg"][i] = sga
            cols["f2_sg"][i] = sgb

            sa = striking_outcome(stats, row["fight_id"], a, b)
            state[a] = _g2_update(ra, rda, sga, rb, rdb, sa, tau)
            state[b] = _g2_update(rb, rdb, sgb, ra, rda, 1.0 - sa, tau)
            last_date[a] = date
            last_date[b] = date

        df["f1_striking_glicko2"] = cols["f1_r"]
        df["f2_striking_glicko2"] = cols["f2_r"]
        df["f1_striking_glicko2_rd"] = cols["f1_rd"]
        df["f2_striking_glicko2_rd"] = cols["f2_rd"]
        df["f1_striking_glicko2_vol"] = cols["f1_sg"]
        df["f2_striking_glicko2_vol"] = cols["f2_sg"]
        return df

    off = {}
    dfn = {}
    names = ["f1_off_r", "f2_off_r", "f1_off_rd", "f2_off_rd", "f1_off_sg", "f2_off_sg",
             "f1_def_r", "f2_def_r", "f1_def_rd", "f2_def_rd", "f1_def_sg", "f2_def_sg"]
    cols = {name: np.empty(n) for name in names}
    for i in range(n):
        row = df.iloc[i]
        a = row["fighter_1_id"]
        b = row["fighter_2_id"]
        date = row["event_date"]
        a_off, a_off_rd, a_off_sg = _inflated(off, a, date)
        b_off, b_off_rd, b_off_sg = _inflated(off, b, date)
        a_def, a_def_rd, a_def_sg = _inflated(dfn, a, date)
        b_def, b_def_rd, b_def_sg = _inflated(dfn, b, date)
        for name, val in [("f1_off_r", a_off), ("f2_off_r", b_off),
                          ("f1_off_rd", a_off_rd), ("f2_off_rd", b_off_rd),
                          ("f1_off_sg", a_off_sg), ("f2_off_sg", b_off_sg),
                          ("f1_def_r", a_def), ("f2_def_r", b_def),
                          ("f1_def_rd", a_def_rd), ("f2_def_rd", b_def_rd),
                          ("f1_def_sg", a_def_sg), ("f2_def_sg", b_def_sg)]:
            cols[name][i] = val

        ga = grappling_outcome(stats, row["fight_id"], a, row["total_fight_seconds"])
        gb = grappling_outcome(stats, row["fight_id"], b, row["total_fight_seconds"])

        off[a] = _g2_update(a_off, a_off_rd, a_off_sg, b_def, b_def_rd, ga, tau)
        dfn[b] = _g2_update(b_def, b_def_rd, b_def_sg, a_off, a_off_rd, 1.0 - ga, tau)
        off[b] = _g2_update(b_off, b_off_rd, b_off_sg, a_def, a_def_rd, gb, tau)
        dfn[a] = _g2_update(a_def, a_def_rd, a_def_sg, b_off, b_off_rd, 1.0 - gb, tau)
        last_date[a] = date
        last_date[b] = date

    df["f1_off_grappling_glicko2"] = cols["f1_off_r"]
    df["f2_off_grappling_glicko2"] = cols["f2_off_r"]
    df["f1_off_grappling_glicko2_rd"] = cols["f1_off_rd"]
    df["f2_off_grappling_glicko2_rd"] = cols["f2_off_rd"]
    df["f1_off_grappling_glicko2_vol"] = cols["f1_off_sg"]
    df["f2_off_grappling_glicko2_vol"] = cols["f2_off_sg"]
    df["f1_def_grappling_glicko2"] = cols["f1_def_r"]
    df["f2_def_grappling_glicko2"] = cols["f2_def_r"]
    df["f1_def_grappling_glicko2_rd"] = cols["f1_def_rd"]
    df["f2_def_grappling_glicko2_rd"] = cols["f2_def_rd"]
    df["f1_def_grappling_glicko2_vol"] = cols["f1_def_sg"]
    df["f2_def_grappling_glicko2_vol"] = cols["f2_def_sg"]
    return df


def _endurance_stats(rounds_df):
    # por pelea-peleador: output por round (para decaimiento) y knockdowns propinados
    detail = {}
    for r in rounds_df.itertuples(index=False):
        key = (r.fight_id, r.fighter_id)
        succ = (r.head_strikes_succ or 0) + (r.body_strikes_succ or 0) + (r.leg_strikes_succ or 0)
        detail.setdefault(key, []).append((r.round, succ, r.knockdowns or 0))
    for key in detail:
        detail[key].sort()
    return detail


def _endurance_score(rounds_own, kd_suffered, finished, ko_loss, total_fight_seconds, num_rounds, w_surv=0.35, w_ret=0.25, w_ko=0.25, w_kd=0.15):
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


def calculate_endurance(df, rounds_df, system="elo", k=32, base=1500.0, base_rd=350.0, base_sigma=0.06, tau=0.5, min_rd=30.0, c=60.0):
    if system not in ["elo", "glicko", "glicko2"]:
        raise ValueError("Sistema desconocido")

    detail = _endurance_stats(rounds_df)
    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)
    last_date = {}
    state = {}

    f1_r = np.empty(n)
    f2_r = np.empty(n)
    f1_rd = np.empty(n)
    f2_rd = np.empty(n)

    def _pre(fid, date):
        if system == "elo":
            return state.get(fid, base), None, None
        if system == "glicko":
            r, rd = state.get(fid, (base, base_rd))
            if fid in last_date and pd.notna(date):
                years = (date - last_date[fid]).days / 365.25
                rd = _glicko_inflate(rd, years, c)
            return r, max(rd, min_rd), None
        r, rd, sg = state.get(fid, (base, base_rd, base_sigma))
        if fid in last_date and pd.notna(date):
            years = (date - last_date[fid]).days / 365.25
            rd = _g2_inflate(rd, sg, years)
        return r, max(rd, min_rd), sg

    for i in range(n):
        row = df.iloc[i]
        a = row["fighter_1_id"]
        b = row["fighter_2_id"]
        date = row["event_date"]
        ra, rda, sga = _pre(a, date)
        rb, rdb, sgb = _pre(b, date)
        f1_r[i] = ra
        f2_r[i] = rb
        f1_rd[i] = rda if rda is not None else 0.0
        f2_rd[i] = rdb if rdb is not None else 0.0

        sa = endurance_outcome(detail, row, a, b)

        if system == "elo":
            ea = 1 / (1 + 10 ** ((rb - ra) / 400))
            state[a] = ra + k * (sa - ea)
            state[b] = rb + k * ((1 - sa) - (1 - ea))
        elif system == "glicko":
            state[a] = _glicko_update(ra, rda, rb, rdb, sa)
            state[b] = _glicko_update(rb, rdb, ra, rda, 1.0 - sa)
        else:
            state[a] = _g2_update(ra, rda, sga, rb, rdb, sa, tau)
            state[b] = _g2_update(rb, rdb, sgb, ra, rda, 1.0 - sa, tau)

        last_date[a] = date
        last_date[b] = date

    suffix = {"elo": "endurance_elo", "glicko": "endurance_glicko", "glicko2": "endurance_glicko2"}[system]
    df[f"f1_{suffix}"] = f1_r
    df[f"f2_{suffix}"] = f2_r
    if system != "elo":
        df[f"f1_{suffix}_rd"] = f1_rd
        df[f"f2_{suffix}_rd"] = f2_rd
    return df


def _norm_name(s):
    s = str(s).lower().strip()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return "".join(ch for ch in s if ch.isalpha())


def add_odds_features(df, odds):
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

def add_ratings(df, rounds_df, system):
    # agrega los 4 ratings de un sistema: striking, grappling ofensivo, grappling defensivo y endurance
    if system not in ["elo", "glicko", "glicko2"]:
        raise ValueError("Sistema desconocido")
    calc = {"elo": calculate_elo, "glicko": calculate_glicko, "glicko2": calculate_glicko2}[system]
    df = calc(df, rounds_df, "striking")
    df = calc(df, rounds_df, "grappling")
    df = calculate_endurance(df, rounds_df, system)
    return df

def add_all_ratings(df, rounds_df, systems=("elo", "glicko", "glicko2")):
    for system in systems:
        df = add_ratings(df, rounds_df, system)
    return df

def rating_cols(df, system):
    # devuelve todas las columnas (f1, f2 y diff) que pertenecen a un sistema de rating
    if system == "elo":
        return [c for c in df.columns if "_elo" in c]
    if system == "glicko":
        return [c for c in df.columns if "glicko" in c and "glicko2" not in c]
    if system == "glicko2":
        return [c for c in df.columns if "glicko2" in c]
    raise ValueError("Sistema desconocido")

# pegar estas dos funciones en feature_engineering.py

def add_matchup_features(df):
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

def drop_redundant_raw(df):
    # elimina los pares f1_/f2_ cuyo diff ya existe, el diff captura la comparacion
    # se conservan las columnas que llevan informacion de nivel absoluto:
    # experiencia total, incertidumbre de rating (_rd), volatilidad (_vol),
    # odds y los matchups (su valor absoluto significa algo, no solo la resta)
    keep = ("total_fights_before", "_rd", "_vol", "prob_open", "prob_close",
            "exp_strikes", "exp_td", "grap_matchup")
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
    print(f"drop_redundant_raw: {len(drop)} columnas eliminadas")
    return df.drop(columns=drop)
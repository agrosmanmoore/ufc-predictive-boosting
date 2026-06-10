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


def calculate_elo(df, rounds_df, type, k=32, base=1500):
    if type not in ["striking", "grappling"]:
        raise ValueError("Tipo de ELO desconocido")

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
    stats = {(r.fight_id, r.fighter_id): r for r in agg.itertuples(index=False)}

    df = df.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    n = len(df)

    if type == "striking":
        rating = {}
        f1_pre = np.empty(n)
        f2_pre = np.empty(n)
        for i in range(n):
            row = df.iloc[i]
            a = row["fighter_1_id"]
            b = row["fighter_2_id"]
            ra = rating.get(a, base)
            rb = rating.get(b, base)
            f1_pre[i] = ra
            f2_pre[i] = rb

            sa = striking_outcome(stats, row["fight_id"], a, b)
            ea = 1 / (1 + 10 ** ((rb - ra) / 400))
            rating[a] = ra + k * (sa - ea)
            rating[b] = rb + k * ((1 - sa) - (1 - ea))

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
        a_off = off.get(a, base)
        b_off = off.get(b, base)
        a_def = dfn.get(a, base)
        b_def = dfn.get(b, base)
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

    df["f1_off_grappling_elo"] = f1_off_pre
    df["f2_off_grappling_elo"] = f2_off_pre
    df["f1_def_grappling_elo"] = f1_def_pre
    df["f2_def_grappling_elo"] = f2_def_pre
    return df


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
    # daño por golpes significativos conectados, ponderado por zona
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


def add_diffs(df, features=None):
    if features is None:
        features = [c.replace("f1_", "") for c in df.columns if c.startswith("f1_")]
    for feat in features:
        c1, c2 = f"f1_{feat}", f"f2_{feat}"
        if c1 in df.columns and c2 in df.columns:
            try:
                df[f"diff_{feat}"] = (
                    pd.to_numeric(df[c1], errors="coerce") -
                    pd.to_numeric(df[c2], errors="coerce")
                )
            except Exception:
                pass
    return df
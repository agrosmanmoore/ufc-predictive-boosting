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
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, fight["event_date"])
            n = len(hist)
            if n == 0:
                for c in cols:
                    row[f"{side}_{c}"] = np.nan
            else:
                row[f"{side}_total_fights_before"] = n
                row[f"{side}_wins_before"] = int(hist["won"].sum())
                row[f"{side}_losses_before"] = int((1 - hist["won"]).sum())
                row[f"{side}_win_rate_before"] = hist["won"].mean()
                row[f"{side}_ko_win_rate"] = hist["ko_result"].mean()
                row[f"{side}_sub_win_rate"] = hist["sub_result"].mean()
                row[f"{side}_dec_win_rate"] = hist["dec_result"].mean()
                row[f"{side}_ko_loss_rate"] = hist["ko_loss"].mean()
                row[f"{side}_sub_loss_rate"] = hist["sub_loss"].mean()
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def add_striking_features(df, long_df):
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        date = fight["event_date"]
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, date)
            if hist.empty:
                for c in ["slpm", "sapm", "str_acc", "kd_per_fight",
                          "head_str_ratio", "body_str_ratio", "leg_str_ratio",
                          "distance_str_ratio", "clinch_str_ratio", "ground_str_ratio",
                          "sig_str_share"]:
                    row[f"{side}_{c}"] = np.nan
            else:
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
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def add_grappling_features(df, long_df):
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, fight["event_date"])
            if hist.empty:
                for c in ["td_avg", "td_acc", "sub_avg", "ctrl_sec_avg", "reversals_avg"]:
                    row[f"{side}_{c}"] = np.nan
            else:
                fight_time = hist["total_fight_seconds"].sum()
                td_s = hist["r_td_succ"].sum()
                td_a = hist["r_td_att"].sum()
                row[f"{side}_td_avg"] = td_s / (fight_time / 60) if fight_time > 0 else np.nan
                row[f"{side}_td_acc"] = td_s / td_a if td_a > 0 else np.nan
                row[f"{side}_sub_avg"] = hist["r_sub_att"].mean()
                row[f"{side}_ctrl_sec_avg"] = hist["r_ctrl_seconds"].mean()
                row[f"{side}_reversals_avg"] = hist["r_reversals"].mean()
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def add_streak(df, long_df):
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

    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, fight["event_date"])
            row[f"{side}_current_streak"] = _streak(hist)
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


def add_days_since_last_fight(df, long_df):
    rows = []
    for _, fight in df.iterrows():
        row = {"fight_id": fight["fight_id"]}
        date = fight["event_date"]
        for side, fid in [("f1", fight["fighter_1_id"]), ("f2", fight["fighter_2_id"])]:
            hist = _hist_before(long_df, fid, date)
            if hist.empty:
                row[f"{side}_days_since_last_fight"] = np.nan
            else:
                last = hist["event_date"].max()
                row[f"{side}_days_since_last_fight"] = (date - last).days if pd.notna(last) else np.nan
        rows.append(row)
    return df.merge(pd.DataFrame(rows), on="fight_id", how="left")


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
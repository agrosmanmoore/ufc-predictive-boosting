"""
auditoria_utils.py

Funciones para la auditoria de predicciones del modelo final:
  - pipeline: carga del artefacto, particion temporal, reentreno, seleccion y shap
  - render: tarjeta tipo stand stats por pelea (hexagono con los features que mas
    pesaron en la decision, un poligono por peleador, tema oscuro con glow)
  - fotos: carga manual de headshots desde photo_dir, contact sheet de revision

Va en la raiz del proyecto, al lado de models.py, utils.py y apuestas.py.
"""

import os
import unicodedata

import numpy as np
import pandas as pd
import joblib
import shap
import xgboost
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
from matplotlib.colors import to_rgb
from matplotlib.image import imread

import utils
import models
from models import XGBoostModel

COL_BG = "#0a0909"
COL_PANEL = "#151313"
COL_EDGE = "#2e2b2b"
COL_GRID = "#332f2f"
COL_TICK = "#4a4444"
COL_TEXT = "#e8e4e4"
COL_MUTED = "#9a9494"
F1_EDGE = "#e8484a"; F1_LO = "#701818"; F1_HI = "#e8484a"
F2_EDGE = "#efecec"; F2_LO = "#3a3636"; F2_HI = "#efecec"
COL_RED = "#bd1a1a"
COL_OK = "#3fd97f"
COL_BAD = "#ff4d4d"


def strip_accents(s):
    nf = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in nf if not unicodedata.combining(c))


def slugify(name):
    s = strip_accents(name).lower()
    out = "".join(c if c.isalnum() else "_" for c in s)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


# pipeline de auditoria

def _field(a, name):
    if isinstance(a, dict):
        return a.get(name)
    return getattr(a, name, None)


def _resolve_xgb(m, _depth=0, _seen=None):
    # busca recursivamente el xgbclassifier adentro de wrappers, calibradores, listas y dicts
    if _seen is None:
        _seen = set()
    if m is None or id(m) in _seen or _depth > 6:
        return None
    _seen.add(id(m))

    if isinstance(m, xgboost.XGBClassifier):
        return m
    if not isinstance(m, (list, tuple, dict)) and hasattr(m, "get_booster"):
        return m

    if isinstance(m, dict):
        hijos = list(m.values())
    elif isinstance(m, (list, tuple)):
        hijos = list(m)
    elif hasattr(m, "__dict__"):
        hijos = list(vars(m).values())
    else:
        return None

    for v in hijos:
        if isinstance(v, (str, bytes, int, float, bool, np.ndarray, pd.DataFrame, pd.Series)):
            continue
        r = _resolve_xgb(v, _depth + 1, _seen)
        if r is not None:
            return r
    return None


def cargar_df_y_config(ruta_dataset, ruta_artifact):
    # del artefacto solo saco features e hiperparametros; el modelo se reentrena despues
    df = pd.read_csv(ruta_dataset, parse_dates=["event_date"])
    try:
        artifact = models.load_artifact(ruta_artifact)
    except Exception:
        artifact = joblib.load(ruta_artifact)

    old_model = _field(artifact, "model")
    if old_model is None:
        estructura = list(artifact.keys()) if isinstance(artifact, dict) else dir(artifact)
        raise ValueError(f"no encontre 'model' en el artifact ({type(artifact)}): {estructura}")
    old_inner = _resolve_xgb(old_model)
    if old_inner is None:
        attrs = list(vars(old_model).keys()) if hasattr(old_model, "__dict__") else dir(old_model)
        raise ValueError(f"no encontre el xgbclassifier interno en {type(old_model)}; atributos: {attrs}")

    feats = _field(artifact, "features")
    if feats is None:
        feats = list(getattr(old_inner, "feature_names_in_", [])) or list(old_inner.get_booster().feature_names)

    param_keys = ["max_depth", "learning_rate", "min_child_weight", "subsample",
                  "colsample_bytree", "gamma", "reg_alpha", "reg_lambda"]
    ip = old_inner.get_params()
    best_config = {k: ip[k] for k in param_keys if k in ip and ip[k] is not None}
    best_config["max_depth"] = int(best_config["max_depth"])
    best_config["min_child_weight"] = int(best_config["min_child_weight"])
    return df, feats, best_config


def preparar_y_entrenar(df, feats, best_config, target, test_n, seed):
    # encodea todo junto para que las dummies sean consistentes, dropea identificadores
    df_sorted = df.sort_values("event_date").reset_index(drop=True)
    drop = [c for c in utils.DEFAULT_DROP if c in df_sorted.columns]
    X_all = pd.get_dummies(df_sorted.drop(columns=drop))
    X_all = X_all.reindex(columns=feats, fill_value=0)
    y_all = df_sorted[target].astype(int)

    n = len(df_sorted)
    train_end = n - test_n
    val_n = int(train_end * 0.1)
    fit_end = train_end - val_n

    X_tr, y_tr = X_all.iloc[:fit_end], y_all.iloc[:fit_end]
    X_va, y_va = X_all.iloc[fit_end:train_end], y_all.iloc[fit_end:train_end]
    X_te = X_all.iloc[train_end:]
    meta_te = df_sorted.iloc[train_end:].reset_index(drop=True)

    model = XGBoostModel(params=best_config, seed=seed)
    model.fit(X_tr, y_tr, X_va, y_va)
    inner = _resolve_xgb(model)
    return df_sorted, X_te, meta_te, model, inner


def seleccionar_y_predecir(X_te, meta_te, model, inner, feats, target,
                           n_fights, min_fights, seed):
    mat = (meta_te["f1_total_fights_before"].fillna(0) >= min_fights) & (meta_te["f2_total_fights_before"].fillna(0) >= min_fights)
    elegibles = np.where(mat.to_numpy())[0]

    rng = np.random.default_rng(seed)
    k = min(n_fights, len(elegibles))
    pos = np.sort(rng.choice(elegibles, size=k, replace=False))

    X_s = X_te.iloc[pos]
    meta_s = meta_te.iloc[pos].reset_index(drop=True)

    proba_f1 = np.asarray(model.predict_proba(X_s))
    if proba_f1.ndim == 2:
        proba_f1 = proba_f1[:, 1]
    pred_f1 = (proba_f1 >= 0.5).astype(int)
    real = meta_s[target].to_numpy()

    # shap en espacio de margin: shap > 0 empuja hacia clase 1 = gana f1
    explainer = shap.TreeExplainer(inner)
    shap_vals = explainer.shap_values(X_s)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    resultados = pd.DataFrame({
        "fecha": meta_s["event_date"].dt.date,
        "f1": meta_s["f1_name"],
        "f2": meta_s["f2_name"],
        "p_f1_gana": proba_f1.round(3),
        "pred": np.where(pred_f1 == 1, "f1", "f2"),
        "real": np.where(real == 1, "f1", "f2"),
    })
    resultados["acierto"] = pred_f1 == real
    return resultados, shap_vals, X_s, meta_s, elegibles


def fotos_faltantes(nombres, photo_dir):
    # peleadores sin foto valida en el directorio
    return [n for n in nombres if load_fighter_image(n, photo_dir) is None]


def revisar_fotos(nombres, photo_dir, cols=6, out_path=None, show=True):
    # contact sheet para detectar fotos equivocadas o faltantes de un vistazo
    import math
    rows = max(1, math.ceil(len(nombres) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.6))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for i, nombre in enumerate(nombres):
        ax = axes[i]
        img = load_fighter_image(nombre, photo_dir)
        if img is not None:
            ax.imshow(crop_portrait(img, 0.8))
            ax.set_title(nombre, fontsize=7, color="#14161a")
        else:
            ax.add_patch(FancyBboxPatch((0.1, 0.1), 0.8, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor="#f3f4f6", edgecolor="#e23b3b", linewidth=1.5,
                                        transform=ax.transAxes))
            ax.set_title(nombre, fontsize=7, color="#e23b3b")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# carga y recorte de fotos para el render

def load_fighter_image(name, photo_dir, bg="#ffffff"):
    if not photo_dir or not os.path.isdir(photo_dir):
        return None
    slug = slugify(name)
    index = {}
    for fn in os.listdir(photo_dir):
        stem, ext = os.path.splitext(fn)
        if ext.lower().lstrip(".") in ("png", "jpg", "jpeg", "webp"):
            index[slugify(stem)] = os.path.join(photo_dir, fn)
    path = index.get(slug)
    if path is None:
        for k, v in index.items():
            if k.startswith(slug) or slug.startswith(k):
                path = v
                break
    if path is None:
        return None
    try:
        img = imread(path)
    except Exception:
        return None
    if img.dtype != np.uint8 and img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        # las headshots de ufc vienen con fondo transparente: lo aplasto sobre el color de fondo
        base = np.array(to_rgb(bg)) * 255.0
        rgb = img[..., :3].astype(float)
        a = img[..., 3:4].astype(float) / 255.0
        img = (rgb * a + base[None, None, :] * (1.0 - a)).astype(np.uint8)
    return img


def crop_portrait(img, target_ratio=0.66):
    h, w = img.shape[:2]
    if w / h > target_ratio:
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        return img[:, x0:x0 + new_w]
    new_h = int(w / target_ratio)
    y0 = (h - new_h) // 2
    return img[y0:y0 + new_h, :]


# features para los ejes del hexagono

def prettify_feature(feat):
    base = feat
    for p in ("diff_", "f1_", "f2_"):
        if base.startswith(p):
            base = base[len(p):]
            break
    base = base.replace("_glicko2", " g2").replace("_glicko", " glk")
    base = base.replace("striking", "str").replace("grappling", "grap")
    base = base.replace("at_fight", "").replace("_before", "")
    base = base.replace("_", " ").strip().upper()
    return base[:13]


def resolve_pair_columns(feat, df_columns):
    if feat.startswith("diff_"):
        base = feat[5:]
    elif feat.startswith(("f1_", "f2_")):
        base = feat[3:]
    else:
        base = feat
    f1col, f2col = f"f1_{base}", f"f2_{base}"
    if f1col in df_columns and f2col in df_columns:
        return f1col, f2col
    return None


def feature_orientation(df, f1col, f2col, target):
    d = (df[f1col] - df[f2col]).to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    m = np.isfinite(d) & np.isfinite(y)
    if m.sum() < 10 or np.nanstd(d[m]) == 0:
        return 1.0
    c = np.corrcoef(d[m], y[m])[0, 1]
    return 1.0 if (not np.isfinite(c) or c >= 0) else -1.0


def percentile_score(value, ref, orientation):
    ref = ref[np.isfinite(ref)]
    if ref.size == 0 or not np.isfinite(value):
        return 0.5
    p = (ref < value).mean()
    if orientation < 0:
        p = 1.0 - p
    return float(np.clip(p, 0.0, 1.0))


def axis_points(scores, R):
    n = len(scores)
    angs = [np.deg2rad(90 - k * 360.0 / n) for k in range(n)]
    pts = np.array([(R * s * np.cos(a), R * s * np.sin(a)) for s, a in zip(scores, angs)])
    return pts, angs


# dibujo

def _radial_img(c_in, c_out, n=256, power=1.0):
    y, x = np.mgrid[0:n, 0:n]
    cx = (n - 1) / 2
    r = np.sqrt((x - cx) ** 2 + (y - cx) ** 2) / (n / 2)
    r = np.clip(r, 0, 1) ** power
    ci, co = np.array(to_rgb(c_in)), np.array(to_rgb(c_out))
    return ci[None, None, :] * (1 - r[..., None]) + co[None, None, :] * r[..., None]


def draw_bg(fig):
    # fondo de toda la figura: gradiente radial oscuro con vetas rojas en las esquinas
    ax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.imshow(_radial_img("#1c1717", COL_BG, power=0.8), extent=(0, 1, 0, 1), origin="lower", aspect="auto", zorder=-10)
    for k in range(6):
        d = k * 0.016
        al = max(0.05, 0.42 - k * 0.07)
        ax.plot([0.006 + d, 0.052 + d], [0.995, 0.905], color=COL_RED, linewidth=2.4, alpha=al, zorder=-9)
        ax.plot([0.994 - d, 0.948 - d], [0.005, 0.095], color=COL_RED, linewidth=2.4, alpha=al, zorder=-9)


def draw_backdrop(ax, R):
    # halo rojo detras del radar y anillo exterior con ticks
    glow = _radial_img("#471414", COL_BG, power=0.65)
    ext = R * 1.55
    im = ax.imshow(glow, extent=(-ext, ext, -ext, ext), origin="lower", zorder=0, alpha=0.9)
    clip = Circle((0, 0), ext, transform=ax.transData)
    ax.add_patch(clip); clip.set_visible(False)
    im.set_clip_path(clip)
    ax.add_patch(Circle((0, 0), R * 1.42, fill=False, edgecolor=COL_TICK, linewidth=2.0, zorder=1))
    ax.add_patch(Circle((0, 0), R * 1.30, fill=False, edgecolor=COL_EDGE, linewidth=1.0, zorder=1))
    for t in range(24):
        a = np.deg2rad(t * 15)
        col = COL_RED if t % 6 == 0 else COL_TICK
        lw = 1.8 if t % 6 == 0 else 1.0
        ax.plot([R * 1.30 * np.cos(a), R * 1.42 * np.cos(a)],
                [R * 1.30 * np.sin(a), R * 1.42 * np.sin(a)], color=col, linewidth=lw, zorder=1)


def draw_grid(ax, R, n_axes=6):
    base = [np.deg2rad(90 - k * 360.0 / n_axes) for k in range(n_axes)]
    for lv in [0.2, 0.4, 0.6, 0.8]:
        ring = [(R * lv * np.cos(a), R * lv * np.sin(a)) for a in base]
        ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=COL_GRID, linewidth=1.0, zorder=2))
    ring = [(R * np.cos(a), R * np.sin(a)) for a in base]
    ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=COL_TICK, linewidth=1.4, zorder=2))
    for a in base:
        ax.plot([0, R * np.cos(a)], [0, R * np.sin(a)], color=COL_GRID, linewidth=1.0, zorder=2)


def gradient_polygon(ax, pts, c_lo, c_hi, alpha, edge):
    # relleno con gradiente vertical clipeado al poligono y borde con glow
    xs, ys = pts[:, 0], pts[:, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if x1 - x0 < 1e-6:
        x1 = x0 + 1e-6
    if y1 - y0 < 1e-6:
        y1 = y0 + 1e-6
    g = np.linspace(0, 1, 256).reshape(-1, 1)
    lo, hi = np.array(to_rgb(c_lo)), np.array(to_rgb(c_hi))
    img = lo[None, None, :] * (1 - g[..., None]) + hi[None, None, :] * g[..., None]
    img = np.repeat(img, 2, axis=1)
    im = ax.imshow(img, extent=(x0, x1, y0, y1), origin="lower",
                   aspect="auto", alpha=alpha, zorder=4, interpolation="bilinear")
    clip = Polygon(pts, closed=True, transform=ax.transData)
    ax.add_patch(clip); clip.set_visible(False)
    im.set_clip_path(clip)
    for lw, al in [(12.0, 0.05), (7.5, 0.10), (4.2, 0.22)]:
        ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor=edge, linewidth=lw, alpha=al, zorder=5))
    ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor=edge, linewidth=1.8, alpha=1.0, zorder=6))
    for x, y in pts:
        ax.add_patch(Circle((x, y), 0.030, facecolor=edge, edgecolor="none", alpha=0.95, zorder=6))


def draw_photo(ax, img, name, c_lo, c_hi):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    bx, by, bw, bh = 0.07, 0.20, 0.86, 0.72
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=COL_PANEL, edgecolor="none", zorder=0))
    if img is not None:
        img = crop_portrait(img, target_ratio=0.66)
        im = ax.imshow(img, extent=(bx, bx + bw, by, by + bh), aspect="auto", zorder=1)
        clip = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05", transform=ax.transData)
        ax.add_patch(clip); clip.set_visible(False)
        im.set_clip_path(clip)
    else:
        ax.add_patch(Circle((0.5, 0.72), 0.14, facecolor=c_hi, alpha=0.18, zorder=1))
        ax.add_patch(Polygon([(0.30, 0.21), (0.70, 0.21), (0.62, 0.56), (0.38, 0.56)], closed=True, facecolor=c_hi, alpha=0.18, zorder=1))
        ax.text(0.5, 0.50, "sin foto", ha="center", va="center", fontsize=9, color=c_hi, zorder=2)
    for lw, al in [(7.0, 0.15), (2.6, 1.0)]:
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor="none", edgecolor=c_hi, linewidth=lw, alpha=al, zorder=3))
    ax.add_patch(FancyBboxPatch((0.10, 0.045), 0.80, 0.105, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=c_lo, edgecolor="none", zorder=4))
    ax.plot([0.10, 0.90], [0.150, 0.150], color=c_hi, linewidth=1.6, alpha=0.9, zorder=5)
    ax.text(0.5, 0.097, name.upper(), ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=5)


def render_fight_card(meta_row, df_ref, feats, sv, row, target,
                      top_k=6, photo_dir=None, out_path=None, show=False):
    f1, f2 = row["f1"], row["f2"]
    p1 = float(row["p_f1_gana"])
    pred_f1 = row["pred"] == "f1"
    winner = f1 if pred_f1 else f2
    p_win = p1 if pred_f1 else 1 - p1
    badge_col = COL_RED if pred_f1 else "#4a4444"
    name_col = F1_HI if pred_f1 else F2_HI
    ok = bool(row["acierto"])
    estado = "ACIERTO" if ok else "FALLO"
    estado_col = COL_OK if ok else COL_BAD
    fecha = str(row["fecha"]) if "fecha" in row else str(pd.Timestamp(meta_row["event_date"]).date())

    orden = np.argsort(np.abs(sv))[::-1][:top_k]
    labels, s1, s2 = [], [], []
    smax = np.abs(sv).max() + 1e-9
    for i in orden:
        labels.append(prettify_feature(feats[i]))
        pair = resolve_pair_columns(feats[i], df_ref.columns)
        if pair is not None:
            f1col, f2col = pair
            ori = feature_orientation(df_ref, f1col, f2col, target)
            ref = np.concatenate([df_ref[f1col].to_numpy(float), df_ref[f2col].to_numpy(float)])
            sc1 = percentile_score(float(meta_row[f1col]), ref, ori)
            sc2 = percentile_score(float(meta_row[f2col]), ref, ori)
        else:
            mag = min(abs(sv[i]) / smax, 1.0)
            sc1, sc2 = (0.5 + 0.5 * mag, 0.5 - 0.5 * mag) if sv[i] > 0 else (0.5 - 0.5 * mag, 0.5 + 0.5 * mag)
        s1.append(sc1); s2.append(sc2)

    R = 1.0
    fig = plt.figure(figsize=(12.5, 7.4), dpi=140)
    fig.patch.set_facecolor(COL_BG)
    draw_bg(fig)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.75, 1.0], left=0.02, right=0.98, top=0.80, bottom=0.03, wspace=0.04)
    ax_l = fig.add_subplot(gs[0, 0]); ax_c = fig.add_subplot(gs[0, 1]); ax_r = fig.add_subplot(gs[0, 2])
    for a in (ax_l, ax_c, ax_r):
        a.set_facecolor("none")

    draw_photo(ax_l, load_fighter_image(f1, photo_dir, bg=COL_PANEL), f1, F1_LO, F1_HI)
    draw_photo(ax_r, load_fighter_image(f2, photo_dir, bg=COL_PANEL), f2, F2_LO, F2_HI)
    ax_c.set_xlim(-1.85, 1.85); ax_c.set_ylim(-1.70, 1.70); ax_c.set_aspect("equal"); ax_c.axis("off")
    draw_backdrop(ax_c, R); draw_grid(ax_c, R, n_axes=len(labels))

    pts1, angs = axis_points(s1, R)
    pts2, _ = axis_points(s2, R)
    gradient_polygon(ax_c, pts2, F2_LO, F2_HI, 0.50, F2_EDGE)
    gradient_polygon(ax_c, pts1, F1_LO, F1_HI, 0.55, F1_EDGE)

    for k, a in enumerate(angs):
        lx, ly = 1.52 * np.cos(a), 1.52 * np.sin(a)
        ha = "center"
        if np.cos(a) > 0.3:
            ha = "left"
        elif np.cos(a) < -0.3:
            ha = "right"
        ax_c.text(lx, ly, labels[k], fontsize=9, ha=ha, va="center", fontweight="bold", color=COL_TEXT, zorder=7)

    head = fig.add_axes([0.0, 0.82, 1.0, 0.16])
    head.axis("off"); head.set_xlim(0, 1); head.set_ylim(0, 1)
    head.add_patch(FancyBboxPatch((0.12, 0.10), 0.76, 0.76, boxstyle="round,pad=0,rounding_size=0.10",
                                  facecolor=COL_PANEL, edgecolor=COL_EDGE, linewidth=1.4))
    head.add_patch(FancyBboxPatch((0.12, 0.10), 0.012, 0.76, boxstyle="round,pad=0,rounding_size=0.006",
                                  facecolor=COL_RED, edgecolor="none"))
    for lw, al in [(6.0, 0.18), (0.0, 0.0)]:
        head.add_patch(FancyBboxPatch((0.150, 0.24), 0.095, 0.50, boxstyle="round,pad=0,rounding_size=0.06",
                                      facecolor="none", edgecolor=badge_col, linewidth=lw, alpha=al))
    head.add_patch(FancyBboxPatch((0.150, 0.24), 0.095, 0.50, boxstyle="round,pad=0,rounding_size=0.06",
                                  facecolor=badge_col, edgecolor="none"))
    head.text(0.1975, 0.50, f"{p_win:.0%}", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
    head.text(0.265, 0.65, "GANADOR PREDICHO", ha="left", va="center", fontsize=8.5, color=COL_MUTED, fontweight="bold")
    head.text(0.265, 0.38, winner.upper(), ha="left", va="center", fontsize=18, fontweight="bold", color=name_col)
    head.add_patch(FancyBboxPatch((0.755, 0.52), 0.105, 0.26, boxstyle="round,pad=0,rounding_size=0.05",
                                  facecolor="none", edgecolor=estado_col, linewidth=1.6))
    head.text(0.8075, 0.65, estado, ha="center", va="center", fontsize=10.5, fontweight="bold", color=estado_col)
    head.text(0.86, 0.34, f"{f1} vs {f2}", ha="right", va="center", fontsize=9.5, color=COL_TEXT)
    head.text(0.86, 0.18, fecha, ha="right", va="center", fontsize=8.5, color=COL_MUTED)

    if out_path:
        fig.savefig(out_path, facecolor=COL_BG, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def generar_tarjetas(resultados, meta_s, df_sorted, feats, shap_vals, target,
                     out_dir, photo_dir=None, top_k=6, show=True):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for j in range(len(resultados)):
        row = resultados.iloc[j]
        fn = f"{j:02d}_{slugify(row['f1'])}_vs_{slugify(row['f2'])}.png"
        out = os.path.join(out_dir, fn)
        render_fight_card(meta_s.iloc[j], df_sorted, feats, shap_vals[j], row, target,
                          top_k=top_k, photo_dir=photo_dir, out_path=out, show=show)
        paths.append(out)
    print(f"listas {len(paths)} tarjetas en {out_dir}")
    return paths
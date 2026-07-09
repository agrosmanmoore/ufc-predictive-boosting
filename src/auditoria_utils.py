"""
auditoria_utils.py

Funciones para la auditoria de predicciones del modelo final:
  - pipeline: carga del artefacto, particion temporal, reentreno, seleccion y shap
  - render: tarjeta tipo stand stats por pelea (hexagono con los features que mas
    pesaron en la decision, un poligono por peleador, tema oscuro con glow)
  - fotos: carga manual de headshots desde photo_dir, contact sheet de revision

Vive en src/, al lado de models.py, utils.py y betting/. Solo lo usa
notebooks/auditoria_predicciones.ipynb.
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
    """Quita acentos y diacriticos de un string.

    Args:
        s: valor a normalizar (se castea a str).

    Returns:
        El string sin diacriticos.
    """
    nf = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in nf if not unicodedata.combining(c))


def slugify(name):
    """Convierte un nombre en un slug apto para nombre de archivo (usado para matchear fotos).

    Args:
        name: nombre a convertir.

    Returns:
        Slug en minusculas, sin acentos, con todo lo no alfanumerico colapsado a "_" y
        sin "_" en los bordes.
    """
    s = strip_accents(name).lower()
    out = "".join(c if c.isalnum() else "_" for c in s)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


# pipeline de auditoria

def _field(a, name):
    """Obtiene un atributo/clave de un objeto que puede ser un dict o una instancia.

    Args:
        a: dict o instancia de la que leer `name`.
        name: nombre del campo a buscar.

    Returns:
        El valor encontrado, o None si no existe.
    """
    if isinstance(a, dict):
        return a.get(name)
    return getattr(a, name, None)


def _resolve_xgb(m, _depth=0, _seen=None):
    """Busca recursivamente el XGBClassifier interno adentro de wrappers, calibradores, listas y dicts.

    Args:
        m: objeto donde buscar (modelo, wrapper, dict, lista, o el propio XGBClassifier).
        _depth: profundidad de recursion actual (uso interno, corta en 6).
        _seen: set de ids ya visitados, para no ciclar (uso interno).

    Returns:
        El `XGBClassifier` (o cualquier objeto con `get_booster`) encontrado, o None si
        no hay ninguno adentro de `m`.
    """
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
    """Carga el dataset con features y extrae las features/hiperparametros del artefacto final.

    Del artefacto solo se usan las features y los hiperparametros del componente
    XGBoost; el modelo en si se reentrena despues (`preparar_y_entrenar`), dejando
    afuera las ultimas peleas para poder auditar predicciones genuinamente OOS.

    Args:
        ruta_dataset: ruta al CSV con features (`dataset_features.csv`).
        ruta_artifact: ruta al artefacto (`final_artifact.pkl`).

    Returns:
        (df, feats, best_config): el dataset, la lista de features, y el dict de
        hiperparametros de XGBoost (max_depth/min_child_weight ya casteados a int).

    Raises:
        ValueError: si el artefacto no tiene un modelo, o si no se encuentra un
            XGBClassifier adentro de ese modelo.
    """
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


def _agregar_medias(X_all, df_sorted, feats):
    """Reconstruye las columnas `media_X` de la reparametrizacion de modelo_final que no vienen en el CSV.

    Sin esto, `reindex(columns=feats)` las llenaria de ceros en silencio.

    Args:
        X_all: DataFrame de features (dummies ya aplicadas), a completar.
        df_sorted: DataFrame original, con las columnas `f1_X`/`f2_X` de las que salen las medias.
        feats: lista de features del artefacto (se buscan las que empiezan con "media_").

    Returns:
        `X_all` con las columnas `media_X` agregadas donde fue posible reconstruirlas
        (imprime un aviso si alguna quedo sin su par f1/f2).
    """
    # reconstruye las columnas media_X de la reparametrizacion de modelo_final,
    # que no existen en dataset_features.csv; sin esto el reindex las llena de ceros
    faltantes = 0
    for f in feats:
        if f.startswith("media_") and f not in X_all.columns:
            base = f[len("media_"):]
            c1, c2 = f"f1_{base}", f"f2_{base}"
            if c1 in df_sorted.columns and c2 in df_sorted.columns:
                X_all[f] = (pd.to_numeric(df_sorted[c1], errors="coerce") + pd.to_numeric(df_sorted[c2], errors="coerce")) / 2
            else:
                faltantes += 1
    if faltantes:
        print(f"aviso: {faltantes} columnas media_ sin par f1/f2 en el dataset, quedan en cero")
    return X_all


def preparar_y_entrenar(df, feats, best_config, target, test_n, seed):
    """Arma el feature set completo y reentrena el modelo dejando afuera las ultimas `test_n` peleas.

    Encodea todo el dataset junto (para que las dummies sean consistentes entre
    train/val/test), reserva las ultimas `test_n` peleas como test genuinamente OOS, y
    un 10% del resto como validacion.

    Args:
        df: dataset con features.
        feats: lista de features del artefacto.
        best_config: hiperparametros de XGBoost.
        target: columna target.
        test_n: cantidad de peleas mas recientes a dejar afuera del reentreno.
        seed: semilla del modelo.

    Returns:
        (df_sorted, X_te, meta_te, model, inner): el dataset ordenado por fecha, las
        features y metadata del tramo de test, el `XGBoostModel` reentrenado, y su
        XGBClassifier interno (para SHAP).
    """
    # encodea todo junto para que las dummies sean consistentes, dropea identificadores
    df_sorted = df.sort_values("event_date").reset_index(drop=True)
    drop = [c for c in utils.DEFAULT_DROP if c in df_sorted.columns]
    X_all = pd.get_dummies(df_sorted.drop(columns=drop))
    X_all = _agregar_medias(X_all, df_sorted, feats)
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
    """Elige una muestra aleatoria de peleas maduras del tramo de test, predice y calcula SHAP.

    Args:
        X_te: features del tramo de test (de `preparar_y_entrenar`).
        meta_te: metadata del tramo de test (mismo orden que `X_te`).
        model: modelo reentrenado (`XGBoostModel`).
        inner: XGBClassifier interno de `model` (para `shap.TreeExplainer`).
        feats: lista de features del modelo.
        target: columna target.
        n_fights: cantidad de peleas a muestrear.
        min_fights: peleas previas minimas de ambos peleadores para ser elegible.
        seed: semilla del muestreo aleatorio.

    Returns:
        (resultados, shap_vals, X_s, meta_s, elegibles): tabla con una fila por pelea
        elegida (fecha, nombres, probabilidad, prediccion, resultado real, acierto),
        los valores SHAP (espacio de margin, positivo = a favor de f1) de esas peleas,
        sus features/metadata, y los indices de todas las peleas elegibles del tramo.
    """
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
    """Peleadores sin foto valida en el directorio.

    Args:
        nombres: lista de nombres de peleadores a chequear.
        photo_dir: carpeta con las fotos.

    Returns:
        Lista de nombres para los que `load_fighter_image` no encontro/pudo leer una foto.
    """
    # peleadores sin foto valida en el directorio
    return [n for n in nombres if load_fighter_image(n, photo_dir) is None]


def revisar_fotos(nombres, photo_dir, cols=6, out_path=None, show=True):
    """Arma un contact sheet (grilla de miniaturas) para detectar fotos equivocadas o faltantes de un vistazo.

    Args:
        nombres: lista de nombres de peleadores a mostrar.
        photo_dir: carpeta con las fotos.
        cols: cantidad de columnas de la grilla.
        out_path: si se pasa, guarda la figura ahi.
        show: si True, llama a `plt.show()`.

    Returns:
        `out_path` (o None si no se guardo).
    """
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
    """Carga la foto de un peleador por nombre (matching por slug, con fallback difuso).

    Busca primero el slug exacto del nombre entre los archivos de `photo_dir`; si no
    matchea, prueba archivos cuyo slug sea prefijo/sufijo del buscado. Las headshots
    con canal alfa (fondo transparente) se aplastan sobre `bg`.

    Args:
        name: nombre del peleador.
        photo_dir: carpeta con las fotos (png/jpg/jpeg/webp).
        bg: color de fondo sobre el que aplastar la transparencia.

    Returns:
        Array de imagen RGB (uint8), o None si no hay carpeta, no hay match, o la
        imagen no se pudo leer.
    """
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
    """Recorta una imagen al centro para forzar un aspect ratio (ancho/alto) dado.

    Args:
        img: array de imagen (H, W, C).
        target_ratio: aspect ratio (ancho/alto) deseado.

    Returns:
        La imagen recortada al centro (por ancho o por alto, segun cual sobre).
    """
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
    """Nombre corto y legible de una feature, para usar como etiqueta de eje del hexagono.

    Args:
        feat: nombre tecnico de la feature (con prefijo diff_/media_/f1_/f2_).

    Returns:
        Etiqueta en mayusculas, sin prefijo, con abreviaturas comunes aplicadas,
        recortada a 13 caracteres.
    """
    base = feat
    for p in ("diff_", "media_", "f1_", "f2_"):
        if base.startswith(p):
            base = base[len(p):]
            break
    base = base.replace("_glicko2", " g2").replace("_glicko", " glk")
    base = base.replace("striking", "str").replace("grappling", "grap")
    base = base.replace("at_fight", "").replace("_before", "")
    base = base.replace("_", " ").strip().upper()
    return base[:13]


def resolve_pair_columns(feat, df_columns):
    """Dado el nombre de una feature (diff_/media_/f1_/f2_), encuentra su par `f1_X`/`f2_X` en el dataset crudo.

    Args:
        feat: nombre de la feature del modelo.
        df_columns: columnas disponibles en el DataFrame de referencia (crudo).

    Returns:
        (f1col, f2col) si ambas existen en `df_columns`, o None si no se puede resolver el par.
    """
    if feat.startswith("diff_"):
        base = feat[5:]
    elif feat.startswith("media_"):
        base = feat[6:]
    elif feat.startswith(("f1_", "f2_")):
        base = feat[3:]
    else:
        base = feat
    f1col, f2col = f"f1_{base}", f"f2_{base}"
    if f1col in df_columns and f2col in df_columns:
        return f1col, f2col
    return None


def feature_orientation(df, f1col, f2col, target):
    """Signo de la correlacion entre `f1col - f2col` y el target, para saber si "mas alto es mejor" en esa feature.

    Args:
        df: DataFrame de referencia (historico) con `f1col`, `f2col` y `target`.
        f1col: columna del lado f1.
        f2col: columna del lado f2.
        target: columna target (1 = gano f1).

    Returns:
        1.0 si un valor mas alto de la diferencia se asocia a que gane f1 (o si no hay
        suficiente evidencia), -1.0 si se asocia a lo contrario.
    """
    d = (df[f1col] - df[f2col]).to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    m = np.isfinite(d) & np.isfinite(y)
    if m.sum() < 10 or np.nanstd(d[m]) == 0:
        return 1.0
    c = np.corrcoef(d[m], y[m])[0, 1]
    return 1.0 if (not np.isfinite(c) or c >= 0) else -1.0


def percentile_score(value, ref, orientation):
    """Percentil de un valor contra una distribucion de referencia, orientado segun si "mas alto es mejor".

    Args:
        value: valor a ubicar.
        ref: array de valores de referencia (ej. la union de ambos lados, historico).
        orientation: 1.0 (mas alto = mejor) o -1.0 (mas bajo = mejor), ver `feature_orientation`.

    Returns:
        Score en [0, 1]; 0.5 si `value` no es finito o `ref` esta vacia.
    """
    ref = ref[np.isfinite(ref)]
    if ref.size == 0 or not np.isfinite(value):
        return 0.5
    p = (ref < value).mean()
    if orientation < 0:
        p = 1.0 - p
    return float(np.clip(p, 0.0, 1.0))


def axis_points(scores, R):
    """Puntos (x, y) de un radar/hexagono a partir de scores en [0, 1] distribuidos en un circulo.

    Args:
        scores: lista de scores en [0, 1], uno por eje.
        R: radio maximo del radar (score=1 cae en el borde).

    Returns:
        (pts, angs): array (n, 2) de coordenadas cartesianas, y la lista de angulos
        (en radianes) de cada eje, arrancando arriba (90°) e ir en sentido horario.
    """
    n = len(scores)
    angs = [np.deg2rad(90 - k * 360.0 / n) for k in range(n)]
    pts = np.array([(R * s * np.cos(a), R * s * np.sin(a)) for s, a in zip(scores, angs)])
    return pts, angs


# dibujo

def _mut_aspect(ax):
    """`mutation_aspect` para que un `FancyBboxPatch` de esquinas redondeadas salga circular en un axes no cuadrado.

    `FancyBboxPatch` redondea en coordenadas de datos: en un axes no cuadrado las
    esquinas salen elipticas sin esta correccion.

    Args:
        ax: Axes de matplotlib.

    Returns:
        El `mutation_aspect` a pasarle al `FancyBboxPatch`.
    """
    # FancyBboxPatch redondea en coordenadas de datos: en un axes no cuadrado las
    # esquinas salen elipticas. esto devuelve el mutation_aspect que las hace circulares
    fig = ax.get_figure()
    bb = ax.get_position()
    w = bb.width * fig.get_figwidth()
    h = bb.height * fig.get_figheight()
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    sx = w / abs(xb - xa)
    sy = h / abs(yb - ya)
    return sx / sy


def _radial_img(c_in, c_out, n=256, power=1.0):
    """Imagen cuadrada con un gradiente radial entre dos colores.

    Args:
        c_in: color en el centro (cualquier formato que entienda `to_rgb`).
        c_out: color en el borde.
        n: resolucion de la imagen (n x n).
        power: exponente aplicado al radio normalizado, para curvar la transicion.

    Returns:
        Array (n, n, 3) con el gradiente radial.
    """
    y, x = np.mgrid[0:n, 0:n]
    cx = (n - 1) / 2
    r = np.sqrt((x - cx) ** 2 + (y - cx) ** 2) / (n / 2)
    r = np.clip(r, 0, 1) ** power
    ci, co = np.array(to_rgb(c_in)), np.array(to_rgb(c_out))
    return ci[None, None, :] * (1 - r[..., None]) + co[None, None, :] * r[..., None]


def draw_bg(fig):
    """Dibuja el fondo de toda la figura: gradiente radial oscuro con vetas rojas en las esquinas.

    Args:
        fig: figura de matplotlib sobre la que dibujar.
    """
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
    """Dibuja el halo rojo detras del radar y el anillo exterior con ticks.

    Args:
        ax: Axes central donde va el radar.
        R: radio del radar (referencia para el tamaño del halo y el anillo).
    """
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
    """Dibuja la grilla poligonal del radar: anillos concentricos y los ejes desde el centro.

    Args:
        ax: Axes central donde va el radar.
        R: radio del radar.
        n_axes: cantidad de ejes/features a mostrar.
    """
    base = [np.deg2rad(90 - k * 360.0 / n_axes) for k in range(n_axes)]
    for lv in [0.2, 0.4, 0.6, 0.8]:
        ring = [(R * lv * np.cos(a), R * lv * np.sin(a)) for a in base]
        ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=COL_GRID, linewidth=1.0, zorder=2))
    ring = [(R * np.cos(a), R * np.sin(a)) for a in base]
    ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=COL_TICK, linewidth=1.4, zorder=2))
    for a in base:
        ax.plot([0, R * np.cos(a)], [0, R * np.sin(a)], color=COL_GRID, linewidth=1.0, zorder=2)


def gradient_polygon(ax, pts, c_lo, c_hi, alpha, edge):
    """Dibuja un poligono (el area de un peleador en el radar) con relleno degrade y borde con glow.

    Args:
        ax: Axes central donde va el radar.
        pts: array (n, 2) de vertices del poligono, ver `axis_points`.
        c_lo: color del relleno en la parte inferior del bounding box.
        c_hi: color del relleno en la parte superior.
        alpha: opacidad del relleno.
        edge: color del borde (y del glow).
    """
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
    """Dibuja el panel lateral de un peleador: su foto (o silueta si falta), con marco y nombre.

    Args:
        ax: Axes lateral (izquierdo o derecho) donde dibujar.
        img: array de imagen del peleador (de `load_fighter_image`), o None.
        name: nombre del peleador, mostrado en la etiqueta inferior.
        c_lo: color del degrade/etiqueta (tono oscuro).
        c_hi: color del marco/silueta (tono claro/saturado).
    """
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    asp = _mut_aspect(ax)
    bx, by, bw, bh = 0.07, 0.20, 0.86, 0.72
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                mutation_aspect=asp, facecolor=COL_PANEL, edgecolor="none", zorder=0))
    if img is not None:
        img = crop_portrait(img, target_ratio=0.66)
        im = ax.imshow(img, extent=(bx, bx + bw, by, by + bh), aspect="auto", zorder=1)
        clip = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                              mutation_aspect=asp, transform=ax.transData)
        ax.add_patch(clip); clip.set_visible(False)
        im.set_clip_path(clip)
    else:
        ax.add_patch(Circle((0.5, 0.72), 0.14, facecolor=c_hi, alpha=0.18, zorder=1))
        ax.add_patch(Polygon([(0.30, 0.21), (0.70, 0.21), (0.62, 0.56), (0.38, 0.56)], closed=True, facecolor=c_hi, alpha=0.18, zorder=1))
        ax.text(0.5, 0.50, "sin foto", ha="center", va="center", fontsize=9, color=c_hi, zorder=2)
    for lw, al in [(7.0, 0.15), (2.6, 1.0)]:
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    mutation_aspect=asp, facecolor="none", edgecolor=c_hi, linewidth=lw, alpha=al, zorder=3))
    ax.add_patch(FancyBboxPatch((0.10, 0.045), 0.80, 0.105, boxstyle="round,pad=0,rounding_size=0.045",
                                mutation_aspect=asp, facecolor=c_lo, edgecolor="none", zorder=4))
    ax.text(0.5, 0.097, name.upper(), ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=5)


def render_fight_card(meta_row, df_ref, feats, sv, row, target,
                      top_k=6, photo_dir=None, out_path=None, show=False):
    """Arma la tarjeta completa de una pelea: fotos, hexagono con los features que mas pesaron, y cabecera.

    Elige los `top_k` features con mayor `|shap|`, y para cada uno ubica a ambos
    peleadores en un percentil (respecto al historico) orientado a favor de quien
    pinta mejor en esa feature; si el feature no tiene un par f1/f2 resoluble, usa la
    magnitud del propio shap como proxy.

    Args:
        meta_row: fila de metadata de la pelea (con las columnas crudas f1_X/f2_X).
        df_ref: DataFrame historico usado como referencia para los percentiles.
        feats: lista de features del modelo (mismo orden que `sv`).
        sv: array de valores SHAP de esta pelea (uno por feature).
        row: fila de `resultados` (fecha, f1, f2, p_f1_gana, pred, [real, acierto]).
        target: columna target (usada por `feature_orientation`).
        top_k: cantidad de features a mostrar en el hexagono.
        photo_dir: carpeta con las fotos de los peleadores.
        out_path: si se pasa, guarda la figura ahi.
        show: si True, llama a `plt.show()`.

    Returns:
        `out_path` (o None si no se guardo).
    """
    f1, f2 = row["f1"], row["f2"]
    p1 = float(row["p_f1_gana"])
    pred_f1 = row["pred"] == "f1"
    winner = f1 if pred_f1 else f2
    p_win = p1 if pred_f1 else 1 - p1
    badge_col = COL_RED if pred_f1 else "#4a4444"
    name_col = F1_HI if pred_f1 else F2_HI
    if "acierto" in row.index and pd.notna(row.get("real", np.nan)):
        ok = bool(row["acierto"])
        estado = "ACIERTO" if ok else "FALLO"
        estado_col = COL_OK if ok else COL_BAD
    else:
        estado = "PENDIENTE"
        estado_col = COL_MUTED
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
    asp_h = _mut_aspect(head)
    head.add_patch(FancyBboxPatch((0.12, 0.10), 0.76, 0.76, boxstyle="round,pad=0,rounding_size=0.022",
                                  mutation_aspect=asp_h, facecolor=COL_PANEL, edgecolor=COL_EDGE, linewidth=1.4))
    head.add_patch(FancyBboxPatch((0.12, 0.10), 0.012, 0.76, boxstyle="round,pad=0,rounding_size=0.005",
                                  mutation_aspect=asp_h, facecolor=COL_RED, edgecolor="none"))
    head.add_patch(FancyBboxPatch((0.150, 0.24), 0.095, 0.50, boxstyle="round,pad=0,rounding_size=0.012",
                                  mutation_aspect=asp_h, facecolor="none", edgecolor=badge_col, linewidth=6.0, alpha=0.18))
    head.add_patch(FancyBboxPatch((0.150, 0.24), 0.095, 0.50, boxstyle="round,pad=0,rounding_size=0.012",
                                  mutation_aspect=asp_h, facecolor=badge_col, edgecolor="none"))
    head.text(0.1975, 0.50, f"{p_win:.0%}", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
    head.text(0.265, 0.65, "GANADOR PREDICHO", ha="left", va="center", fontsize=8.5, color=COL_MUTED, fontweight="bold")
    head.text(0.265, 0.38, winner.upper(), ha="left", va="center", fontsize=18, fontweight="bold", color=name_col)
    head.add_patch(FancyBboxPatch((0.745, 0.52), 0.105, 0.26, boxstyle="round,pad=0,rounding_size=0.009",
                                  mutation_aspect=asp_h, facecolor="none", edgecolor=estado_col, linewidth=1.6))
    head.text(0.7975, 0.65, estado, ha="center", va="center", fontsize=10.5, fontweight="bold", color=estado_col)
    head.text(0.85, 0.38, f"{f1} vs {f2}", ha="right", va="center", fontsize=9.5, color=COL_TEXT)
    head.text(0.85, 0.23, fecha, ha="right", va="center", fontsize=8.5, color=COL_MUTED)

    if out_path:
        fig.savefig(out_path, facecolor=COL_BG, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def generar_tarjetas(resultados, meta_s, df_sorted, feats, shap_vals, target,
                     out_dir, photo_dir=None, top_k=6, show=True):
    """Genera y guarda una tarjeta (`render_fight_card`) por cada pelea de `resultados`.

    Args:
        resultados: DataFrame de `seleccionar_y_predecir`/`predecir_evento`.
        meta_s: metadata de esas mismas peleas (mismo orden que `resultados`).
        df_sorted: DataFrame historico usado como referencia para los percentiles.
        feats: lista de features del modelo.
        shap_vals: array de valores SHAP, una fila por pelea.
        target: columna target.
        out_dir: carpeta donde guardar los PNG.
        photo_dir: carpeta con las fotos de los peleadores.
        top_k: cantidad de features a mostrar por tarjeta.
        show: si True, muestra cada tarjeta ademas de guardarla.

    Returns:
        Lista de rutas de los PNG generados.
    """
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


# prediccion de eventos futuros

def _norm_nombre(s):
    """Normaliza un nombre para matching: sin acentos, solo letras, minusculas.

    Args:
        s: nombre a normalizar.

    Returns:
        String normalizado (solo caracteres alfabeticos en minuscula).
    """
    s = strip_accents(str(s)).lower()
    return "".join(c for c in s if c.isalpha())


def _clave_tokens(s):
    """Clave de matching insensible al orden de las palabras (ej. "Wang Cong" y "Cong Wang" dan lo mismo).

    Args:
        s: nombre a normalizar.

    Returns:
        String con los tokens normalizados y ordenados alfabeticamente, concatenados.
    """
    # clave insensible al orden de las palabras: "Wang Cong" y "Cong Wang" dan lo mismo
    return "".join(sorted(_norm_nombre(t) for t in str(s).split()))


def _indexar_peleadores(df_raw):
    """Indexa la ultima aparicion de cada peleador en el dataset crudo, con sus atributos estaticos.

    Args:
        df_raw: dataset crudo, con columnas `f1_/f2_name`, `dob`, `stance`, `height_cm`,
            `reach_cm`, `weight_lbs`, `fighter_1_id`/`fighter_2_id` y `event_date`.

    Returns:
        (idx, idx_tok): dos dicts que mapean, respectivamente, el nombre normalizado
        (`_norm_nombre`) y la clave insensible al orden de palabras (`_clave_tokens`)
        a la fila mas reciente de ese peleador.
    """
    # ultima aparicion de cada peleador en el dataset crudo, con atributos estaticos
    regs = []
    for side, fid_col in [("f1", "fighter_1_id"), ("f2", "fighter_2_id")]:
        sub = pd.DataFrame({
            "name": df_raw[f"{side}_name"],
            "dob": df_raw[f"{side}_dob"],
            "stance": df_raw[f"{side}_stance"],
            "height_cm": df_raw[f"{side}_height_cm"],
            "reach_cm": df_raw[f"{side}_reach_cm"],
            "weight_lbs": df_raw[f"{side}_weight_lbs"],
            "fighter_id": df_raw[fid_col],
            "event_date": df_raw["event_date"],
        })
        regs.append(sub)
    todos = pd.concat(regs, ignore_index=True).sort_values("event_date")
    idx = {}
    idx_tok = {}
    for _, r in todos.iterrows():
        idx[_norm_nombre(r["name"])] = r
        idx_tok[_clave_tokens(r["name"])] = r
    return idx, idx_tok


def construir_features_evento(peleas, event_date, ruta_dataset="../data/dataset.csv",
                              ruta_fights="../data/fights.csv", ruta_rounds="../data/rounds.csv",
                              aliases=None):
    """Inyecta una cartelera futura como filas sinteticas y corre el mismo pipeline de feature engineering.

    Como todas las features son "antes de la pelea", el pipeline calcula el estado
    actual de cada peleador sin leakage: los ratings pre-pelea se registran antes de
    usar el resultado, asi que el placeholder `fighter_1_won=0` de las filas sinteticas
    nunca contamina las features. Matchea cada nombre de `peleas` contra el historial
    del dataset (exacto, por alias, o por clave insensible al orden de palabras).

    Args:
        peleas: lista de dicts `{"f1":..., "f2":..., "weight_class":..., "num_rounds": opcional}`.
        event_date: fecha del evento a predecir.
        ruta_dataset: ruta al dataset crudo (`data/dataset.csv`); default relativo a
            `notebooks/` (unico caller: `auditoria_predicciones.ipynb`).
        ruta_fights: ruta a `data/fights.csv`.
        ruta_rounds: ruta a `data/rounds.csv`.
        aliases: dict opcional `{nombre_como_lo_escribiste: nombre_como_esta_en_el_dataset}`.

    Returns:
        DataFrame con las peleas historicas + las inyectadas, ya con todo el feature
        engineering aplicado (mismo pipeline que `modelo_final.ipynb`).

    Raises:
        ValueError: si ninguna pelea de `peleas` pudo matchearse contra el dataset.
    """
    # defaults relativos a notebooks/ (unico caller: auditoria_predicciones.ipynb),
    # que es donde vive data/ un nivel arriba
    # inyecta las peleas futuras como filas sinteticas en el dataset crudo y corre
    # el mismo pipeline de feature engineering de modelo_final. como las features son
    # todas "before", el pipeline les calcula el estado actual de cada peleador sin
    # leakage. los ratings pre-pelea se registran antes de usar el resultado, asi que
    # el placeholder fighter_1_won=0 nunca contamina las features.
    import feature_engineering as fe

    ali = {_norm_nombre(k): v for k, v in (aliases or {}).items()}

    df = pd.read_csv(ruta_dataset, parse_dates=["event_date"])
    fights = pd.read_csv(ruta_fights)
    rounds = pd.read_csv(ruta_rounds)
    df = df[(df["draw"] == 0) & (df["no_contest"] == 0)].reset_index(drop=True)
    fecha = pd.Timestamp(event_date)
    print(f"ultimo evento en el dataset: {df['event_date'].max().date()} | evento a predecir: {fecha.date()}")

    idx, idx_tok = _indexar_peleadores(df)

    def buscar(nombre):
        """Resuelve un nombre contra el indice: tal cual, luego por alias, luego por clave insensible al orden."""
        # prueba el nombre tal cual, despues el alias, y por ultimo la clave
        # insensible al orden de palabras; el alias nunca pisa un match exacto
        candidatos = [nombre]
        if _norm_nombre(nombre) in ali:
            candidatos.append(ali[_norm_nombre(nombre)])
        for c in candidatos:
            r = idx.get(_norm_nombre(c))
            if r is not None:
                return r
        for c in candidatos:
            r = idx_tok.get(_clave_tokens(c))
            if r is not None:
                return r
        return None

    filas = []
    for j, p in enumerate(peleas):
        r1, r2 = buscar(p["f1"]), buscar(p["f2"])
        if r1 is None or r2 is None:
            falta = [n for n, r in [(p["f1"], r1), (p["f2"], r2)] if r is None]
            print(f"salteada {p['f1']} vs {p['f2']}: sin historial en el dataset para {falta}")
            continue
        fila = {
            "fight_id": f"evento_{j:02d}",
            "event_date": fecha,
            "weight_class": p["weight_class"],
            "num_rounds": p.get("num_rounds", 3),
            "fighter_1_id": r1["fighter_id"],
            "fighter_2_id": r2["fighter_id"],
            "fighter_1_won": 0,
            "ko_win": 0, "sub_win": 0, "decision_win": 0,
            "draw": 0, "no_contest": 0,
            "total_fight_seconds": 0, "finish_round": np.nan,
        }
        for side, r in [("f1", r1), ("f2", r2)]:
            fila[f"{side}_name"] = r["name"]
            fila[f"{side}_dob"] = r["dob"]
            fila[f"{side}_stance"] = r["stance"]
            fila[f"{side}_height_cm"] = r["height_cm"]
            fila[f"{side}_reach_cm"] = r["reach_cm"]
            fila[f"{side}_weight_lbs"] = r["weight_lbs"]
        filas.append(fila)

    if not filas:
        raise ValueError("ninguna pelea del evento pudo matchearse contra el dataset")
    print(f"peleas inyectadas: {len(filas)} de {len(peleas)}")

    df = pd.concat([df, pd.DataFrame(filas)], ignore_index=True)

    long_df = fe.build_long_df(fights, rounds, df)
    df = fe.add_age_at_fight(df)
    df = fe.add_stance_dummies(df)
    df = fe.add_physical_diff(df)
    df = fe.add_record_features(df, long_df)
    df = fe.add_streak(df, long_df)
    df = fe.add_days_since_last_fight(df, long_df)
    df = fe.add_frame_features(df, division_col="weight_class")
    df = fe.add_division_change(df, division_col="weight_class")
    df = fe.add_striking_features(df, long_df)
    df = fe.add_grappling_features(df, long_df)
    df = fe.add_all_ratings(df, rounds)
    df = fe.add_matchup_features(df)
    df = fe.add_diffs(df)
    df = fe.drop_redundant_raw(df)
    return df


def _a_espacio_modelo(df):
    """Replica la Seccion 7 de modelo_final: saca glicko2 y reparametriza tripletes f1/f2/diff a (diff, media).

    Args:
        df: DataFrame con features ya calculadas (salida de `construir_features_evento`
            o el pipeline de `modelo_final.ipynb`).

    Returns:
        `df` en el mismo espacio de features que usa el modelo de produccion.
    """
    # replica la seccion 7 de modelo_final: sin glicko2 y tripletes f1/f2/diff a (diff, media)
    df = df.drop(columns=[c for c in df.columns if "glicko2" in c])
    excluir = {"total_fights_before"}
    tripletes = sorted(
        c[len("diff_"):] for c in df.columns
        if c.startswith("diff_")
        and f"f1_{c[len('diff_'):]}" in df.columns
        and f"f2_{c[len('diff_'):]}" in df.columns
        and c[len("diff_"):] not in excluir
    )
    for base in tripletes:
        df[f"media_{base}"] = (df[f"f1_{base}"] + df[f"f2_{base}"]) / 2
    df = df.drop(columns=[f"{p}_{b}" for b in tripletes for p in ("f1", "f2")])
    return df


def _matriz(frame, feats):
    """Reindexa un DataFrame a la lista de features del modelo y castea todo a numerico.

    Args:
        frame: DataFrame de origen.
        feats: lista de columnas esperadas por el modelo.

    Returns:
        DataFrame con exactamente las columnas de `feats` (0 donde falten), numerico.
    """
    X = frame.reindex(columns=feats, fill_value=0)
    return X.apply(pd.to_numeric, errors="coerce")


def _p1(model, X):
    """P(gana f1) en 1-D, sea cual sea la forma que devuelva predict_proba.

    Args:
        model: cualquier modelo con `predict_proba`.
        X: features.

    Returns:
        Array 1-D con P(gana f1).
    """
    p = np.asarray(model.predict_proba(X))
    return p[:, 1] if p.ndim == 2 else p


def predecir_evento(df_fe, feats, best_config, target, seed, val_frac=0.1):
    """Reentrena el blend logistic+xgboost de produccion y predice las peleas futuras inyectadas.

    Replica el `train_predict_fn` de `modelo_final.ipynb`: XGBoost + logistic en blend
    50/50, calibrado con isotonic sobre el ultimo tramo de validacion temporal
    (excluyendo las filas sinteticas del evento, que van todas a prediccion). El SHAP
    de las tarjetas sale del componente XGBoost del blend.

    Args:
        df_fe: DataFrame de `construir_features_evento` (historico + evento inyectado).
        feats: lista de features del modelo.
        best_config: hiperparametros de XGBoost.
        target: columna target.
        seed: semilla del modelo.
        val_frac: fraccion del historico (mas reciente) usada como validacion/calibracion.

    Returns:
        (resultados, shap_vals, X_pr, meta_fe, df_ref): tabla con una fila por pelea del
        evento (fecha, nombres, probabilidad, prediccion), los valores SHAP de esas
        peleas, sus features, su metadata, y el DataFrame historico (sin las filas
        sinteticas) para usar como referencia en `render_fight_card`.
    """
    # replica train_predict_fn de modelo_final: xgboost + logistic en blend 50/50,
    # calibrado con isotonica sobre el ultimo tramo de validacion temporal.
    # el shap de las tarjetas sale del componente xgboost del blend.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score

    df_m = _a_espacio_modelo(df_fe.copy())
    es_futura = df_m["fight_id"].astype(str).str.startswith("evento_")
    hist = df_m[~es_futura].sort_values("event_date").reset_index(drop=True)
    futu = df_m[es_futura].reset_index(drop=True)

    n = len(hist)
    fit_end = n - int(n * val_frac)
    X_tr = _matriz(hist.iloc[:fit_end], feats)
    X_va = _matriz(hist.iloc[fit_end:], feats)
    X_pr = _matriz(futu, feats)
    y_tr = hist.iloc[:fit_end][target].astype(int).to_numpy()
    y_va = hist.iloc[fit_end:][target].astype(int).to_numpy()

    xgb = XGBoostModel(params=best_config, seed=seed)
    xgb.fit(X_tr, y_tr, X_va, y_va)
    med = X_tr.median()
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    logit.fit(X_tr.fillna(med), y_tr)

    def proba(X):
        return 0.5 * logit.predict_proba(X.fillna(med))[:, 1] + 0.5 * _p1(xgb, X)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(proba(X_va), y_va)
    auc_va = roc_auc_score(y_va, proba(X_va))
    p = iso.transform(proba(X_pr))

    inner = _resolve_xgb(xgb)
    explainer = shap.TreeExplainer(inner)
    shap_vals = explainer.shap_values(X_pr)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    meta_fe = df_fe[df_fe["fight_id"].astype(str).str.startswith("evento_")].reset_index(drop=True)
    df_ref = df_fe[~df_fe["fight_id"].astype(str).str.startswith("evento_")].reset_index(drop=True)

    resultados = pd.DataFrame({
        "fecha": meta_fe["event_date"].dt.date,
        "f1": meta_fe["f1_name"],
        "f2": meta_fe["f2_name"],
        "p_f1_gana": np.round(p, 3),
        "pred": np.where(p >= 0.5, "f1", "f2"),
    })
    print(f"entrenado con {len(X_tr):,} peleas | val: {len(X_va):,} | auc del blend en validacion: {auc_va:.4f}")
    return resultados, shap_vals, X_pr, meta_fe, df_ref

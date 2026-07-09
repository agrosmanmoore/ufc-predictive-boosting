
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Estilo global
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"]   = False
plt.rcParams["axes.spines.right"] = False


# 1. Overview general del dataset

def eda_overview(df: pd.DataFrame) -> None:
    """Resumen rapido del dataset: shape, tipos de columna, nulos y primeras filas.

    Args:
        df: DataFrame a resumir.
    """
    print(f"Shape: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    print(f"\nTipos de columnas:")
    print(df.dtypes.value_counts().to_string())
    print(f"\nValores nulos por columna (solo las que tienen):")
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0].sort_values(ascending=False)
    if nulls.empty:
        print("  Ninguno")
    else:
        pct = (nulls / len(df) * 100).round(1)
        print(pd.DataFrame({"nulos": nulls, "%": pct}).to_string())
    print(f"\nPrimeras filas:")
    display_cols = [c for c in df.columns if c in [
        "fight_id", "event_date", "f1_name", "f2_name",
        "weight_class", "result", "fighter_1_won"
    ]]
    print(df[display_cols].head(5).to_string(index=False) if display_cols else df.head(5).to_string())


# 2. Target

def eda_target(df: pd.DataFrame) -> None:
    """Grafica el balance de clases del target y la evolucion del win rate de f1 por año.

    Args:
        df: DataFrame con la columna "fighter_1_won" (y "event_date" para el segundo panel).
    """
    if "fighter_1_won" not in df.columns:
        print("Columna 'fighter_1_won' no encontrada.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Balance de clases
    counts = df["fighter_1_won"].value_counts().sort_index()
    labels = ["Fighter 2 gana (0)", "Fighter 1 gana (1)"]
    bars = axes[0].bar(labels, counts.values, color=["#e07b7b", "#7ba8e0"], width=0.5)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                     f"{val:,}\n({val/len(df)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Balance del target")
    axes[0].set_ylabel("Peleas")
    axes[0].set_ylim(0, counts.max() * 1.2)

    # Evolucion temporal (win rate del fighter_1 por año)
    if "event_date" in df.columns:
        tmp = df[df["fighter_1_won"].notna()].copy()
        tmp["year"] = pd.to_datetime(tmp["event_date"]).dt.year
        win_rate = tmp.groupby("year")["fighter_1_won"].mean()
        axes[1].plot(win_rate.index, win_rate.values, marker="o", color="#7ba8e0", linewidth=2)
        axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="50%")
        axes[1].set_title("Win rate del fighter_1 por año")
        axes[1].set_ylabel("Win rate")
        axes[1].set_ylim(0.3, 0.7)
        axes[1].legend()
    else:
        axes[1].axis("off")

    plt.tight_layout()
    plt.show()


# 3. Valores faltantes

def eda_missing(df: pd.DataFrame, threshold: float = 0.01) -> None:
    """Grafico de barras del % de valores faltantes por columna, para las que superan `threshold`.

    Args:
        df: DataFrame a inspeccionar.
        threshold: fraccion minima de faltantes para que una columna se muestre.
    """
    nulls = df.isnull().mean().sort_values(ascending=False)
    nulls = nulls[nulls > threshold]

    if nulls.empty:
        print(f"No hay columnas con mas de {threshold*100:.0f}% de valores faltantes.")
        return

    fig, ax = plt.subplots(figsize=(10, max(4, len(nulls) * 0.35)))
    colors = ["#e07b7b" if v > 0.3 else "#f0b97d" if v > 0.1 else "#7ba8e0" for v in nulls.values]
    ax.barh(nulls.index, nulls.values * 100, color=colors)
    ax.set_xlabel("% faltante")
    ax.set_title("Valores faltantes por columna")
    ax.axvline(10, color="gray", linestyle="--", linewidth=1, label="10%")
    ax.axvline(30, color="red", linestyle="--", linewidth=1, label="30%")
    ax.legend()
    plt.tight_layout()
    plt.show()


# 4. Variables fisicas (dataset raw)

def eda_physical(df: pd.DataFrame) -> None:
    """Distribuciones fisicas (altura/alcance/peso) de f1 vs f2, su diferencia vs el target, y stance.

    Args:
        df: DataFrame crudo con columnas f1_/f2_height_cm, reach_cm, weight_lbs y stance.
    """
    physical_cols = ["height_cm", "reach_cm", "weight_lbs"]
    available = [c for c in physical_cols if f"f1_{c}" in df.columns]

    if not available:
        print("No se encontraron columnas fisicas (f1_height_cm, etc.)")
        return

    fig, axes = plt.subplots(len(available), 2, figsize=(14, len(available) * 3.5))
    if len(available) == 1:
        axes = [axes]

    for i, col in enumerate(available):
        c1, c2 = f"f1_{col}", f"f2_{col}"
        data1 = pd.to_numeric(df[c1], errors="coerce").dropna()
        data2 = pd.to_numeric(df[c2], errors="coerce").dropna()

        # Distribucion superpuesta
        axes[i][0].hist(data1, bins=40, alpha=0.6, color="#7ba8e0", label="Fighter 1")
        axes[i][0].hist(data2, bins=40, alpha=0.6, color="#e07b7b", label="Fighter 2")
        axes[i][0].set_title(f"Distribucion de {col}")
        axes[i][0].set_xlabel(col)
        axes[i][0].legend()

        # Diferencia f1 - f2 vs target
        if "fighter_1_won" in df.columns:
            diff = pd.to_numeric(df[c1], errors="coerce") - pd.to_numeric(df[c2], errors="coerce")
            tmp = pd.DataFrame({"diff": diff, "won": df["fighter_1_won"]}).dropna()
            tmp.groupby("won")["diff"].plot.kde(ax=axes[i][1], legend=True)
            axes[i][1].set_title(f"Diferencia {col} (f1 - f2) por resultado")
            axes[i][1].set_xlabel(f"diff_{col}")
            axes[i][1].legend(["Fighter 2 gana", "Fighter 1 gana"])

    plt.tight_layout()
    plt.show()

    # Stance
    if "f1_stance" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, side in zip(axes, ["f1", "f2"]):
            counts = df[f"{side}_stance"].value_counts()
            ax.bar(counts.index, counts.values, color="#7ba8e0")
            ax.set_title(f"Stance — {side}")
            ax.set_ylabel("Frecuencia")
            plt.setp(ax.get_xticklabels(), rotation=30)
        plt.tight_layout()
        plt.show()


# 5. Analisis por categoria (weight class, etc.)

def eda_by_category(df: pd.DataFrame, col: str = "weight_class", target: str = "fighter_1_won") -> None:
    """Cantidad de peleas y win rate del fighter_1 desglosados por una columna categorica.

    Args:
        df: DataFrame con `col` y `target`.
        col: columna categorica a desglosar (ej. "weight_class").
        target: columna target usada para el win rate.
    """
    if col not in df.columns:
        print(f"Columna '{col}' no encontrada.")
        return

    tmp = df[[col, target]].dropna()
    stats = tmp.groupby(col)[target].agg(["mean", "count"]).rename(
        columns={"mean": "win_rate", "count": "n_fights"}
    ).sort_values("n_fights", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(stats) * 0.4)))

    # Cantidad de peleas
    axes[0].barh(stats.index[::-1], stats["n_fights"][::-1], color="#7ba8e0")
    axes[0].set_title(f"Peleas por {col}")
    axes[0].set_xlabel("Peleas")

    # Win rate
    colors = ["#7ba8e0" if v >= 0.5 else "#e07b7b" for v in stats["win_rate"][::-1]]
    axes[1].barh(stats.index[::-1], stats["win_rate"][::-1], color=colors)
    axes[1].axvline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title(f"Win rate del fighter_1 por {col}")
    axes[1].set_xlabel("Win rate")
    axes[1].set_xlim(0, 1)

    plt.tight_layout()
    plt.show()
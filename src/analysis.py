
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# Estilo global
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"]   = False
plt.rcParams["axes.spines.right"] = False


# 1. Overview general del dataset

def eda_overview(df: pd.DataFrame) -> None:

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


# 5. Distribucion de features numericas (post feature engineering)

def eda_feature_distributions(df: pd.DataFrame, prefix: str = "f1_", exclude: list = None) -> None:

    exclude = exclude or ["f1_height_cm", "f1_reach_cm", "f1_weight_lbs", "f1_dob", "f1_stance"]
    cols = [c for c in df.columns
            if c.startswith(prefix)
            and c not in exclude
            and pd.api.types.is_numeric_dtype(df[c])]

    if not cols:
        print(f"No hay columnas numericas con prefijo '{prefix}'.")
        return

    n = len(cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        data = df[col].dropna()
        axes[i].hist(data, bins=40, color="#7ba8e0", edgecolor="white", linewidth=0.5)
        axes[i].set_title(col.replace(prefix, ""), fontsize=9)
        axes[i].set_ylabel("")
        axes[i].xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2g"))

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Distribuciones — {prefix}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


# 6. Features vs target

def eda_feature_vs_target(df: pd.DataFrame, features: list = None, target: str = "fighter_1_won") -> None:

    if target not in df.columns:
        print(f"Columna '{target}' no encontrada.")
        return

    if features is None:
        features = [c for c in df.columns
                    if c.startswith("diff_")
                    and pd.api.types.is_numeric_dtype(df[c])]

    if not features:
        print("No se encontraron features para graficar.")
        return

    n = len(features)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(features):
        tmp = df[[col, target]].dropna()
        for val, label, color in [(0, "F2 gana", "#e07b7b"), (1, "F1 gana", "#7ba8e0")]:
            subset = tmp[tmp[target] == val][col]
            if len(subset) > 10:
                subset.plot.kde(ax=axes[i], label=label, color=color, linewidth=2)
        axes[i].set_title(col, fontsize=9)
        axes[i].legend(fontsize=8)
        axes[i].set_ylabel("")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Features vs Target (KDE)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


# 7. Matriz de correlacion

def eda_correlation(df: pd.DataFrame, prefix: str = "diff_", target: str = "fighter_1_won", top_n: int = 20) -> None:

    num_cols = [c for c in df.columns
                if c.startswith(prefix)
                and pd.api.types.is_numeric_dtype(df[c])]

    if not num_cols:
        print(f"No hay columnas numericas con prefijo '{prefix}'.")
        return

    corr_with_target = None
    if target in df.columns:
        corr_with_target = df[num_cols].corrwith(df[target]).abs().sort_values(ascending=False)
        top_cols = corr_with_target.head(top_n).index.tolist()
    else:
        top_cols = num_cols[:top_n]

    # Barplot correlacion con target
    if corr_with_target is not None:
        fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))
        top_corr = corr_with_target.head(top_n)
        colors = ["#7ba8e0" if v >= 0 else "#e07b7b" for v in top_corr.values]
        ax.barh(top_corr.index[::-1], top_corr.values[::-1], color=colors[::-1])
        ax.set_title(f"Top {top_n} correlaciones con '{target}'")
        ax.set_xlabel("|correlacion|")
        plt.tight_layout()
        plt.show()

    # Heatmap de correlacion entre features
    corr_matrix = df[top_cols].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    fig, ax = plt.subplots(figsize=(max(8, top_n * 0.6), max(6, top_n * 0.55)))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=False,
        cmap="coolwarm",
        center=0,
        vmin=-1, vmax=1,
        linewidths=0.3,
        ax=ax,
        cbar_kws={"shrink": 0.7}
    )
    ax.set_title(f"Matriz de correlacion — {prefix}*")
    plt.tight_layout()
    plt.show()


# 8. Analisis de diffs

def eda_diffs(df: pd.DataFrame, target: str = "fighter_1_won") -> None:
    """
    Boxplots de las columnas diff_* separadas por resultado.
    Util para ver que diferencias entre peleadores impactan en quien gana.
    """
    diff_cols = [c for c in df.columns
                 if c.startswith("diff_")
                 and pd.api.types.is_numeric_dtype(df[c])]

    if not diff_cols or target not in df.columns:
        print("No se encontraron columnas diff_* o el target no existe.")
        return

    # Boxplots
    n = len(diff_cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(diff_cols):
        tmp = df[[col, target]].dropna()
        groups = [tmp[tmp[target] == v][col].values for v in [0, 1]]
        bp = axes[i].boxplot(groups, labels=["F2 gana", "F1 gana"],
                             patch_artist=True, notch=False,
                             medianprops={"color": "black", "linewidth": 2})
        bp["boxes"][0].set_facecolor("#e07b7b")
        bp["boxes"][1].set_facecolor("#7ba8e0")
        axes[i].set_title(col.replace("diff_", ""), fontsize=9)
        axes[i].axhline(0, color="gray", linestyle="--", linewidth=0.8)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Diferencias (f1 - f2) por resultado", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


# 9. Analisis por categoria (weight class, etc.)

def eda_by_category(df: pd.DataFrame, col: str = "weight_class", target: str = "fighter_1_won") -> None:
 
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


# 10. Resultado por metodo

def eda_finish_methods(df: pd.DataFrame) -> None:

    method_cols = [c for c in ["ko_win", "sub_win", "decision_win"] if c in df.columns]
    if not method_cols:
        print("No se encontraron columnas de metodo de victoria.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Proporcion global
    totals = {c.replace("_win", "").upper(): df[c].sum() for c in method_cols}
    axes[0].bar(totals.keys(), totals.values(),
                color=["#e07b7b", "#7ba8e0", "#7bc9a0"])
    axes[0].set_title("Metodos de victoria")
    axes[0].set_ylabel("Peleas")
    for k, v in zip(totals.keys(), totals.values()):
        axes[0].text(list(totals.keys()).index(k), v + 20,
                     f"{v:,}\n({v/sum(totals.values())*100:.1f}%)",
                     ha="center", va="bottom", fontsize=9)

    # Evolucion temporal
    if "event_date" in df.columns:
        tmp = df.copy()
        tmp["year"] = pd.to_datetime(tmp["event_date"]).dt.year
        yearly = tmp.groupby("year")[method_cols].mean()
        for col, color in zip(method_cols, ["#e07b7b", "#7ba8e0", "#7bc9a0"]):
            axes[1].plot(yearly.index, yearly[col],
                         label=col.replace("_win", "").upper(),
                         color=color, marker="o", linewidth=2)
        axes[1].set_title("Proporcion de metodos por año")
        axes[1].set_ylabel("Proporcion")
        axes[1].legend()
    else:
        axes[1].axis("off")

    plt.tight_layout()
    plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

# ── Reproducibilidad ──────────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)

# ── 1. Carga y preprocesamiento (igual que tu código) ─────────────────────────
data = load_breast_cancer()
X    = pd.DataFrame(data.data, columns=data.feature_names)
y    = pd.Series(data.target, name="target")

sel      = VarianceThreshold(threshold=0.01)
X_sel    = sel.fit_transform(X)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_sel)

N = X_scaled.shape[0]
print(f"Dataset: {N} observaciones, {X_scaled.shape[1]} variables tras filtrado")


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSENSUS CLUSTERING — función principal
# ═══════════════════════════════════════════════════════════════════════════════

def consensus_clustering(X, K, B=200, subsample=0.8, random_state=42):
    """
    Calcula la matriz de consenso M para un K dado.

    Parámetros
    ----------
    X            : array (N, p)  datos preprocesados
    K            : int           número de clústeres
    B            : int           número de iteraciones de remuestreo
    subsample    : float         fracción de observaciones por iteración (0-1)
    random_state : int           semilla base

    Devuelve
    --------
    M   : array (N, N)  matriz de consenso, valores en [0, 1]
    """
    rng   = np.random.default_rng(random_state)
    N     = X.shape[0]
    numer = np.zeros((N, N))   # veces que i y j caen en el mismo clúster
    denom = np.zeros((N, N))   # veces que i y j están ambos en la submuestra

    n_sub = int(np.floor(subsample * N))

    for b in range(B):
        # 1) Submuestra sin reemplazamiento
        idx = rng.choice(N, size=n_sub, replace=False)
        idx_sorted = np.sort(idx)

        # 2) K-means sobre la submuestra
        km = KMeans(n_clusters=K, n_init=5, random_state=int(rng.integers(1e6)))
        labels_sub = km.fit_predict(X[idx_sorted])

        # 3) Actualizar matrices de indicadores
        # denom: todos los pares (i, j) ambos en la submuestra
        ix, jx = np.meshgrid(idx_sorted, idx_sorted, indexing="ij")
        denom[ix, jx] += 1

        # numer: pares (i, j) con la misma etiqueta
        lx, ly = np.meshgrid(labels_sub, labels_sub, indexing="ij")
        same   = (lx == ly).astype(float)
        numer[ix, jx] += same

    # Evitar divisiones por cero (diagonal siempre > 0)
    with np.errstate(invalid="ignore"):
        M = np.where(denom > 0, numer / denom, 0.0)

    # Simetrizar por si hay diferencias numéricas mínimas
    M = (M + M.T) / 2
    np.fill_diagonal(M, 1.0)
    return M


def cdf_consensus(M, n_bins=100):
    """CDF de los valores fuera de la diagonal de M."""
    vals  = M[np.triu_indices_from(M, k=1)]   # triángulo superior
    bins  = np.linspace(0, 1, n_bins + 1)
    hist, _ = np.histogram(vals, bins=bins, density=True)
    cdf   = np.cumsum(hist) / hist.sum()
    mids  = (bins[:-1] + bins[1:]) / 2
    return mids, cdf


def delta_k(cdfs):
    """
    Δ(K) = [área CDF_K - área CDF_{K-1}] / área CDF_{K-1}
    Mide la ganancia relativa de estabilidad al pasar de K-1 a K clústeres.
    """
    areas = [float(np.sum((cdf[:-1] + cdf[1:]) / 2 * np.diff(x))) for x, cdf in cdfs]
    deltas = []
    for i in range(1, len(areas)):
        if areas[i - 1] > 0:
            deltas.append((areas[i] - areas[i - 1]) / areas[i - 1])
        else:
            deltas.append(0.0)
    return deltas


# ═══════════════════════════════════════════════════════════════════════════════
#  PARTE A — Análisis de consistencia para K = 2 (objetivo principal)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[1/3] Calculando matriz de consenso para K=2 (B=200)...")
M2 = consensus_clustering(X_scaled, K=2, B=200, subsample=0.8, random_state=SEED)

# Ordenar observaciones por clúster jerárquico sobre M2 (para visualización limpia)
dist_M2    = 1 - M2
link_M2    = linkage(dist_M2[np.triu_indices(N, k=1)], method="average")
order_M2   = dendrogram(link_M2, no_plot=True)["leaves"]
labels_M2  = fcluster(link_M2, t=2, criterion="maxclust") - 1   # 0 o 1

print(f"   Distribución de clústeres K=2: {np.bincount(labels_M2)}")

# Estadísticas de consistencia
vals_intra, vals_inter = [], []
for i in range(N):
    for j in range(i + 1, N):
        if labels_M2[i] == labels_M2[j]:
            vals_intra.append(M2[i, j])
        else:
            vals_inter.append(M2[i, j])

vals_intra = np.array(vals_intra)
vals_inter = np.array(vals_inter)
print(f"   Consenso medio INTRA-clúster : {vals_intra.mean():.4f} ± {vals_intra.std():.4f}")
print(f"   Consenso medio INTER-clúster : {vals_inter.mean():.4f} ± {vals_inter.std():.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PARTE B — Barrido de K=2..6 para Δ(K) y CDF comparada
# ═══════════════════════════════════════════════════════════════════════════════

K_range = range(2, 7)
print(f"\n[2/3] Calculando matrices de consenso para K={list(K_range)} (B=100)...")

matrices = {}
cdfs_all = []
for K in K_range:
    print(f"   K={K}...", end=" ", flush=True)
    M_k = consensus_clustering(X_scaled, K=K, B=100, subsample=0.8,
                                random_state=SEED)
    matrices[K] = M_k
    cdfs_all.append(cdf_consensus(M_k))
    print("listo")

deltas = delta_k(cdfs_all)


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALIZACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[3/3] Generando figuras...")

PURPLE  = "#534AB7"
TEAL    = "#1D9E75"
CORAL   = "#D85A30"
AMBER   = "#BA7517"
GRAY    = "#888780"
LGRAY   = "#F1EFE8"
DGRAY   = "#444441"

plt.rcParams.update({
    "font.family":     "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid":       True,
    "grid.alpha":      0.35,
    "grid.linestyle":  "--",
    "axes.facecolor":  "white",
    "figure.facecolor":"white",
})

# ── Figura 1: Matriz de consenso + histograma de valores ─────────────────────
fig1 = plt.figure(figsize=(14, 6))
gs   = gridspec.GridSpec(1, 2, width_ratios=[1.6, 1], figure=fig1,
                          wspace=0.35)

# 1a) Heatmap de M2 reordenada
ax_heat = fig1.add_subplot(gs[0])
M2_ord  = M2[np.ix_(order_M2, order_M2)]

im = ax_heat.imshow(M2_ord, cmap="RdYlGn", vmin=0, vmax=1,
                    interpolation="nearest", aspect="auto")
plt.colorbar(im, ax=ax_heat, fraction=0.035, pad=0.02,
             label="Índice de consenso M(i,j)")

# Marcar fronteras de clúster
labels_ord = labels_M2[order_M2]
boundaries = np.where(np.diff(labels_ord))[0] + 1
for b in boundaries:
    ax_heat.axhline(b - 0.5, color=DGRAY, lw=1.2, ls="--", alpha=0.7)
    ax_heat.axvline(b - 0.5, color=DGRAY, lw=1.2, ls="--", alpha=0.7)

# Etiquetas de clúster en el margen
unique_labels = np.unique(labels_ord)
for lbl in unique_labels:
    pos = np.where(labels_ord == lbl)[0]
    mid = (pos[0] + pos[-1]) / 2
    ax_heat.annotate(f"Clúster {lbl+1}\n(n={len(pos)})",
                     xy=(-0.02, mid / N),
                     xycoords=("axes fraction", "data"),
                     ha="right", va="center", fontsize=9,
                     color=PURPLE if lbl == 0 else TEAL)

ax_heat.set_title("Matriz de consenso — K=2 (B=200 iteraciones)",
                  fontsize=11, pad=10)
ax_heat.set_xlabel("Observaciones (reordenadas)", fontsize=9)
ax_heat.set_ylabel("Observaciones (reordenadas)", fontsize=9)
ax_heat.set_xticks([])
ax_heat.set_yticks([])

# 1b) Histograma intra vs inter
ax_hist = fig1.add_subplot(gs[1])
ax_hist.hist(vals_intra, bins=40, color=TEAL,   alpha=0.75,
             label=f"Intra-clúster\n(μ={vals_intra.mean():.3f})",
             density=True, edgecolor="white", linewidth=0.4)
ax_hist.hist(vals_inter, bins=40, color=CORAL,  alpha=0.75,
             label=f"Inter-clúster\n(μ={vals_inter.mean():.3f})",
             density=True, edgecolor="white", linewidth=0.4)

ax_hist.axvline(0.5, color=DGRAY, ls=":", lw=1.2, label="Umbral 0.5")
ax_hist.set_xlabel("Valor de consenso M(i,j)", fontsize=9)
ax_hist.set_ylabel("Densidad", fontsize=9)
ax_hist.set_title("Distribución de valores de consenso", fontsize=11, pad=10)
ax_hist.legend(fontsize=8.5, framealpha=0.6)
ax_hist.set_xlim(0, 1)

fig1.suptitle("Consensus Clustering — Dataset cáncer de mama",
              fontsize=13, fontweight="bold", y=1.01)
fig1.savefig("fig1_consensus_matrix.png",
             dpi=150, bbox_inches="tight")
print("   fig1_consensus_matrix.png guardada")


# ── Figura 2: CDF por K + Δ(K) ───────────────────────────────────────────────
fig2, axes = plt.subplots(1, 2, figsize=(13, 5))
colors_k   = [PURPLE, TEAL, CORAL, AMBER, GRAY]

ax_cdf = axes[0]
for i, (K, (x, cdf)) in enumerate(zip(K_range, cdfs_all)):
    ax_cdf.plot(x, cdf, color=colors_k[i], lw=1.8,
                label=f"K={K}")
ax_cdf.set_xlabel("Valor de consenso M(i,j)", fontsize=9)
ax_cdf.set_ylabel("CDF acumulada", fontsize=9)
ax_cdf.set_title("CDF del consenso por número de clústeres K", fontsize=11)
ax_cdf.legend(fontsize=9, framealpha=0.6)
ax_cdf.set_xlim(0, 1)
ax_cdf.set_ylim(0, 1)

# Anotación: CDF ideal bimodal
ax_cdf.annotate("CDF ideal:\nescalón en 0 y 1\n(máxima estabilidad)",
                xy=(0.05, 0.95), fontsize=8, color=DGRAY,
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=GRAY, alpha=0.7))

ax_dk = axes[1]
k_vals_delta = list(K_range)[1:]   # Δ empieza en K=3
bars = ax_dk.bar(k_vals_delta, deltas,
                 color=[colors_k[i] for i in range(1, len(k_vals_delta) + 1)],
                 edgecolor="white", linewidth=0.6, alpha=0.85, width=0.5)

# Etiquetar barras
for bar, d in zip(bars, deltas):
    ax_dk.text(bar.get_x() + bar.get_width() / 2,
               bar.get_height() + 0.001,
               f"{d:.4f}", ha="center", va="bottom", fontsize=8.5)

# Marcar el K óptimo
k_opt = k_vals_delta[int(np.argmax(deltas))]
ax_dk.axvline(k_opt, color=CORAL, ls="--", lw=1.4,
              label=f"K óptimo = {k_opt}")
ax_dk.set_xlabel("Número de clústeres K", fontsize=9)
ax_dk.set_ylabel("Δ(K) — ganancia relativa de estabilidad", fontsize=9)
ax_dk.set_title("Criterio Δ(K) para selección de K", fontsize=11)
ax_dk.legend(fontsize=9, framealpha=0.6)
ax_dk.set_xticks(k_vals_delta)

fig2.suptitle("Selección de K mediante Consensus Clustering",
              fontsize=13, fontweight="bold")
fig2.tight_layout()
fig2.savefig("fig2_delta_k.png",
             dpi=150, bbox_inches="tight")
print("   fig2_delta_k.png guardada")


# ── Figura 3: Observaciones ambiguas (M cerca de 0.5) ─────────────────────────
ambiguous_thr = 0.25   # M(i,j) ∈ [0.25, 0.75] → ambiguo
ambig_score   = np.zeros(N)
for i in range(N):
    row = M2[i, :]
    ambig_score[i] = np.mean((row > ambiguous_thr) & (row < (1 - ambiguous_thr)))

# Comparar con etiqueta real (diagnóstico)
df_ambig = pd.DataFrame({
    "ambig_score": ambig_score,
    "consenso_propio_cluster": [
        np.mean(M2[i, labels_M2 == labels_M2[i]]) for i in range(N)
    ],
    "label_real": y.values,
    "cluster_consenso": labels_M2
})

fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))

ax_sc = axes3[0]
colors_pts = [TEAL if l == 0 else PURPLE for l in labels_M2]
sc = ax_sc.scatter(range(N), df_ambig["consenso_propio_cluster"],
                   c=colors_pts, alpha=0.55, s=18, edgecolors="none")
ax_sc.axhline(0.5, color=CORAL, ls="--", lw=1.2,
              label="Umbral de ambigüedad (0.5)")
ax_sc.set_xlabel("Índice de observación", fontsize=9)
ax_sc.set_ylabel("Consenso medio con su propio clúster", fontsize=9)
ax_sc.set_title("Cohesión individual — ¿cuán firme es cada asignación?",
                fontsize=11)

from matplotlib.patches import Patch
legend_els = [Patch(facecolor=TEAL,   label="Clúster 1"),
              Patch(facecolor=PURPLE, label="Clúster 2")]
ax_sc.legend(handles=legend_els + [
    plt.Line2D([0], [0], color=CORAL, ls="--", lw=1.2,
               label="Umbral 0.5")
], fontsize=8.5, framealpha=0.6)

# Histograma del consenso propio
ax_hc = axes3[1]
for lbl, col, name in [(0, TEAL, "Clúster 1"), (1, PURPLE, "Clúster 2")]:
    vals = df_ambig.loc[df_ambig["cluster_consenso"] == lbl,
                        "consenso_propio_cluster"]
    ax_hc.hist(vals, bins=30, color=col, alpha=0.72, density=True,
               label=f"{name} (n={len(vals)}, μ={vals.mean():.3f})",
               edgecolor="white", linewidth=0.4)

ax_hc.axvline(0.5, color=CORAL, ls="--", lw=1.2)
ax_hc.set_xlabel("Consenso medio con su clúster", fontsize=9)
ax_hc.set_ylabel("Densidad", fontsize=9)
ax_hc.set_title("Distribución de cohesión individual por clúster", fontsize=11)
ax_hc.legend(fontsize=8.5, framealpha=0.6)

n_ambig = (df_ambig["consenso_propio_cluster"] < 0.5).sum()
print(f"\n   Observaciones con consenso propio < 0.5 (ambiguas): {n_ambig} "
      f"({100*n_ambig/N:.1f}%)")

fig3.suptitle("Identificación de observaciones ambiguas — K=2",
              fontsize=13, fontweight="bold")
fig3.tight_layout()
fig3.savefig("fig3_ambiguous_obs.png",
             dpi=150, bbox_inches="tight")
print("   fig3_ambiguous_obs.png guardada")

print("\n¡Hecho! Las tres figuras han sido exportadas.")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "experiments/outputs/plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "model_1 (qwen2.5:1.5b)": BASE / "experiments/outputs/reconstructions/model_1/summary_all_10_docs.csv",
    "model_2 (gemma3:1b)": BASE / "experiments/outputs/reconstructions/model_2/summary_all_10_docs.csv",
}

frames = []
for label, path in MODEL_FILES.items():
    df = pd.read_csv(path)
    df["model_label"] = label
    df["mask_strategy"] = df["tag"].str.split("_", n=2).str[2]
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

ALGOS = ["ppm", "bwt", "deflate"]
ALGO_LABELS = {"ppm": "PPM", "bwt": "BWT", "deflate": "Deflate"}
RATIOS = [0.1, 0.4, 0.8]
STRATEGIES = ["anchor_preservation", "content_band", "function_only", "random_stratified"]
STRAT_LABELS = {
    "anchor_preservation": "Anchor\nPreservation",
    "content_band": "Content\nBand",
    "function_only": "Function\nOnly",
    "random_stratified": "Random\nStratified",
}

# 1. Rapporto di compressione per codec, tasso di elisione e modello vs Baseline
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
x = np.arange(len(RATIOS))
w = 0.26

for ax, algo in zip(axes, ALGOS):
    sub = data[data["algorithm"] == algo]
    m1 = [sub[(sub["model_label"].str.startswith("model_1")) & (sub["ratio_target"] == r)]["ratio_combined"].mean() for r in RATIOS]
    m2 = [sub[(sub["model_label"].str.startswith("model_2")) & (sub["ratio_target"] == r)]["ratio_combined"].mean() for r in RATIOS]
    base = [sub[sub["ratio_target"] == r]["baseline_ratio"].mean() for r in RATIOS]

    b0 = ax.bar(x - w, base, width=w, label="Baseline classica", color="#7f8c8d")
    b1 = ax.bar(x, m1, width=w, label="model_1 (qwen2.5:1.5b)", color="#2b5c8f")
    b2 = ax.bar(x + w, m2, width=w, label="model_2 (gemma3:1b)", color="#d97724")

    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, rotation=90)

    ax.set_title(f"Codec: {ALGO_LABELS[algo]}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r*100)}%" for r in RATIOS])
    ax.set_xlabel("Target di elisione")
    ax.set_ylim(0, 0.50)

axes[0].set_ylabel("Rapporto di compressione (compresso / originale)")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)
fig.suptitle("Confronto Compression Ratio: Baseline vs model_1 e model_2 (media su 10 doc)", y=1.04, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "01_compression_ratio_by_codec_and_target.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. Confronto strategie di mascheramento su PPM
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
x = np.arange(len(STRATEGIES))
w = 0.25
colors_r = {0.1: "#1f77b4", 0.4: "#ff7f0e", 0.8: "#2ca02c"}

for ax, m_prefix, title in zip(
    axes,
    ["model_1", "model_2"],
    ["model_1 (qwen2.5:1.5b) — Codec PPM", "model_2 (gemma3:1b) — Codec PPM"],
):
    sub = data[(data["algorithm"] == "ppm") & (data["model_label"].str.startswith(m_prefix))]
    base_ppm = sub["baseline_ratio"].mean()
    ax.axhline(base_ppm, color="#444444", linestyle=":", linewidth=1.4, label=f"Baseline PPM ({base_ppm:.3f})")

    for idx, r in enumerate(RATIOS):
        vals = [sub[(sub["mask_strategy"] == s) & (sub["ratio_target"] == r)]["ratio_combined"].mean() for s in STRATEGIES]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=f"Elisione {int(r*100)}%", color=colors_r[r])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, rotation=90)

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([STRAT_LABELS[s] for s in STRATEGIES])
    ax.set_ylim(0, 0.44)

axes[0].set_ylabel("ratio_combined (PPM)")
axes[1].legend(loc="upper right", frameon=True)
fig.suptitle("Impatto delle Strategie di Selezione sul Rapporto di Compressione (PPM)", y=1.02, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "02_ratio_by_mask_strategy_ppm.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 3. Trade-off Exact Hits (=) vs Fedeltà Cross-Hardware
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
ppm_data = data[data["algorithm"] == "ppm"]
x = np.arange(len(STRATEGIES))
w = 0.35

hits_m1 = [ppm_data[(ppm_data["model_label"].str.startswith("model_1")) & (ppm_data["mask_strategy"] == s)]["n_model_hits_eq"].mean() for s in STRATEGIES]
hits_m2 = [ppm_data[(ppm_data["model_label"].str.startswith("model_2")) & (ppm_data["mask_strategy"] == s)]["n_model_hits_eq"].mean() for s in STRATEGIES]

b1 = ax1.bar(x - w/2, hits_m1, width=w, label="model_1 (qwen2.5:1.5b)", color="#2b5c8f")
b2 = ax1.bar(x + w/2, hits_m2, width=w, label="model_2 (gemma3:1b)", color="#d97724")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
ax1.set_title("Exact Hits (=) Medi per Documento")
ax1.set_ylabel("Numero medio di predizioni esatte (=)")
ax1.set_xticks(x)
ax1.set_xticklabels([STRAT_LABELS[s] for s in STRATEGIES])
ax1.set_ylim(0, np.nanmax(hits_m1 + hits_m2) * 1.18)
ax1.legend(frameon=True)

fid_m1 = [ppm_data[(ppm_data["model_label"].str.startswith("model_1")) & (ppm_data["mask_strategy"] == s)]["word_fidelity_pct"].mean() for s in STRATEGIES]
fid_m2 = [ppm_data[(ppm_data["model_label"].str.startswith("model_2")) & (ppm_data["mask_strategy"] == s)]["word_fidelity_pct"].mean() for s in STRATEGIES]

b3 = ax2.bar(x - w/2, fid_m1, width=w, label="model_1 (qwen2.5:1.5b)", color="#2b5c8f")
b4 = ax2.bar(x + w/2, fid_m2, width=w, label="model_2 (gemma3:1b)", color="#d97724")
for bars in (b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.3f}%", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
ax2.set_title("Fedeltà Testuale Cross-Hardware (Linux -> Metal)")
ax2.set_ylabel("Parole identiche rispetto all'originale (%)")
ax2.set_xticks(x)
ax2.set_xticklabels([STRAT_LABELS[s] for s in STRATEGIES])
fid_min = min(99.70, np.nanmin(fid_m1 + fid_m2) - 0.08)
ax2.set_ylim(fid_min, 100.03)
ax2.legend(loc="lower right", frameon=True)

fig.suptitle("Trade-off Predizioni Esatte (=) vs Determinismo Cross-Hardware", y=1.02, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "03_exact_hits_vs_fidelity.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 4. Heatmap Overhead rispetto alla Baseline (vs_baseline su PPM)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, m_prefix, title in zip(
    axes,
    ["model_1", "model_2"],
    ["model_1 (qwen2.5:1.5b) — vs_baseline (PPM)", "model_2 (gemma3:1b) — vs_baseline (PPM)"],
):
    sub = data[(data["algorithm"] == "ppm") & (data["model_label"].str.startswith(m_prefix))]
    piv = sub.pivot_table(index="mask_strategy", columns="ratio_target", values="vs_baseline", aggfunc="mean").reindex(STRATEGIES)
    im = ax.imshow(piv.values, cmap="YlOrRd", vmin=1.05, vmax=max(1.25, float(np.nanmax(piv.values))), aspect="auto")
    ax.set_xticks(range(len(RATIOS)))
    ax.set_xticklabels([f"{int(r*100)}%" for r in RATIOS])
    ax.set_yticks(range(len(STRATEGIES)))
    ax.set_yticklabels([s.replace("_", " ") for s in STRATEGIES])
    ax.set_xlabel("Target di elisione")
    ax.set_title(title)
    for i in range(len(STRATEGIES)):
        for j in range(len(RATIOS)):
            ax.text(j, i, f"{piv.values[i, j]:.3f}x", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle("Fattore Moltiplicativo rispetto alla Baseline PPM (1.000x = Parità)", y=1.03, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "04_overhead_vs_baseline_heatmap.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Grafici esportati in:", OUT_DIR)
for p in sorted(OUT_DIR.glob("*.png")):
    print(" -", p.name)

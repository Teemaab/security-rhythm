import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Permet d'importer simulator.py que le script soit lancé depuis la racine ou depuis src/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulator import (
    generate_synthetic_dataset,
    inject_sponge_attack,
    load_guide_dataset,
    run_simulation,
)

# =============================================================================
# STYLE DE PUBLICATION SCIENTIFIQUE (IEEE / ACM)
# =============================================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,   # Polices vectorielles TrueType requises par IEEE/ACM
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

# Palette daltonien-friendly (Okabe-Ito)
COLORS = {
    "Security_Rhythm": "#0072B2",  # Bleu profond
    "Adaptive_Naive":  "#E69F00",  # Orange ambré
    "FIFO":            "#D55E00",  # Rouge vermillon
}
MARKERS = {
    "Security_Rhythm": "o",
    "Adaptive_Naive":  "s",
    "FIFO":            "^",
}
LABELS = {
    "Security_Rhythm": "Security Rhythm (Lyapunov + $H_{z,t}$)",
    "Adaptive_Naive":  "Adaptive Naive (w/o $H_{z,t}$)",
    "FIFO":            "Event-Driven SOAR (FIFO)",
}


def load_data(mode: str, steps: int, seed: int):
    sim_dir = Path("sim_inputs")
    if mode == "guide" and (sim_dir / "alerts_eval.parquet").exists():
        return load_guide_dataset(sim_dir)
    return generate_synthetic_dataset(n_steps=steps, seed=seed)


# =============================================================================
# EXPÉRIENCE 1 : BALAYAGE DE V (FRONTIÈRE DE PARETO [O(1/V), O(V)])
# =============================================================================
def run_v_sweep(
    mode: str,
    steps: int,
    budget: float,
    v_values: List[float],
    seeds: List[int],
    out_dir: Path,
):
    print(f"[Exp 1/2] Balayage du paramètre V = {v_values} sur {len(seeds)} seeds...")
    rows = []

    for seed in seeds:
        base_alerts, _, metadata = load_data(mode, steps, seed)

        # Baselines de référence (indépendantes de V)
        for base_ctrl in ("FIFO", "Adaptive_Naive"):
            res = run_simulation(
                base_alerts, metadata, controller_name=base_ctrl,
                budget_ratio=budget, V=25.0, seed=seed
            )
            res["V"] = np.nan
            res["Seed"] = seed
            rows.append(res)

        # Balayage de V pour Security Rhythm
        for v in v_values:
            res = run_simulation(
                base_alerts, metadata, controller_name="Security_Rhythm",
                budget_ratio=budget, V=v, seed=seed
            )
            res["V"] = v
            res["Seed"] = seed
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pareto_v_sweep.csv", index=False)

    # Agrégation moyenne et écart-type
    sr_df = df[df["Controller"] == "Security_Rhythm"].groupby("V").agg(
        mttd_mean=("MTTD_P95_s", "mean"),
        mttd_std=("MTTD_P95_s", "std"),
        rec_mean=("Weighted_Recall", "mean"),
        rec_std=("Weighted_Recall", "std"),
    ).reset_index().sort_values("V")

    fig, ax = plt.subplots(figsize=(5.4, 3.8))

    # Courbe de Pareto Security Rhythm
    ax.errorbar(
        sr_df["mttd_mean"], sr_df["rec_mean"],
        xerr=sr_df["mttd_std"].fillna(0), yerr=sr_df["rec_std"].fillna(0),
        color=COLORS["Security_Rhythm"], marker=MARKERS["Security_Rhythm"],
        capsize=3, label=LABELS["Security_Rhythm"], zorder=4
    )

    # Annotation des valeurs de V directement sur la courbe
    for row in sr_df.itertuples():
        ax.annotate(
            f"V={int(row.V) if row.V >= 1 else row.V}",
            (row.mttd_mean, row.rec_mean),
            textcoords="offset points", xytext=(6, 5),
            fontsize=8, color=COLORS["Security_Rhythm"], fontweight="bold"
        )

    # Points de référence FIFO et Adaptive Naive
    for base_ctrl in ("Adaptive_Naive", "FIFO"):
        sub = df[df["Controller"] == base_ctrl]
        ax.errorbar(
            sub["MTTD_P95_s"].mean(), sub["Weighted_Recall"].mean(),
            xerr=sub["MTTD_P95_s"].std() if len(seeds) > 1 else 0,
            yerr=sub["Weighted_Recall"].std() if len(seeds) > 1 else 0,
            color=COLORS[base_ctrl], marker=MARKERS[base_ctrl],
            markersize=8, linestyle="None", capsize=3,
            label=LABELS[base_ctrl], zorder=5
        )

    ax.set_xlabel("MTTD P95 (seconds) — Lower is Better")
    ax.set_ylabel("Weighted Incident Recall (%) — Higher is Better")
    ax.set_title(f"Lyapunov $[O(1/V), O(V)]$ Trade-off (Budget = {int(budget*100)}%)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_dir / "fig1_pareto_v_sweep.pdf")
    fig.savefig(out_dir / "fig1_pareto_v_sweep.png")
    plt.close(fig)
    print(f"          -> Figure sauvegardée : {out_dir / 'fig1_pareto_v_sweep.pdf'}")


# =============================================================================
# EXPÉRIENCE 2 : RÉSILIENCE AUX SPONGE ATTACKS (INTENSITÉ DE SATURATION)
# =============================================================================
def run_sponge_sweep(
    mode: str,
    steps: int,
    budget: float,
    v_fixed: float,
    sponge_rates: List[int],
    seeds: List[int],
    out_dir: Path,
):
    print(f"[Exp 2/2] Balayage Sponge Attack rates = {sponge_rates} sur {len(seeds)} seeds...")
    rows = []

    for seed in seeds:
        base_alerts, decoy_scores, metadata = load_data(mode, steps, seed)

        for rate in sponge_rates:
            if rate == 0:
                dataset = base_alerts
            else:
                dataset = inject_sponge_attack(
                    base_alerts, decoy_scores, metadata,
                    decoy_zone="Email", target_zones=("Identity", "Endpoint"),
                    flood_rate_per_step=rate, seed=seed + rate
                )

            for ctrl in ("FIFO", "Adaptive_Naive", "Security_Rhythm"):
                res = run_simulation(
                    dataset, metadata, controller_name=ctrl,
                    budget_ratio=budget, V=v_fixed, seed=seed
                )
                res["Sponge_Rate"] = rate
                res["Seed"] = seed
                rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sponge_intensity_sweep.csv", index=False)

    # Figure à deux panneaux : (a) Rappel Critique, (b) Stabilité (Chattering)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    for ctrl in ("Security_Rhythm", "Adaptive_Naive", "FIFO"):
        sub = df[df["Controller"] == ctrl].groupby("Sponge_Rate").agg(
            rec_mean=("Critical_Recall", "mean"),
            rec_std=("Critical_Recall", "std"),
            chat_mean=("Chattering_24h", "mean"),
            chat_std=("Chattering_24h", "std"),
        ).reset_index()

        # Panneau (a) : Critical Recall sous Sponge Attack
        ax1.plot(
            sub["Sponge_Rate"], sub["rec_mean"],
            color=COLORS[ctrl], marker=MARKERS[ctrl], label=LABELS[ctrl]
        )
        if len(seeds) > 1:
            std_r = sub["rec_std"].fillna(0)
            ax1.fill_between(
                sub["Sponge_Rate"],
                np.clip(sub["rec_mean"] - std_r, 0, 100),
                np.clip(sub["rec_mean"] + std_r, 0, 100),
                color=COLORS[ctrl], alpha=0.15
            )

        # Panneau (b) : Regime Chattering Rate (effets de l'hystérésis + dwell time)
        ax2.plot(
            sub["Sponge_Rate"], sub["chat_mean"],
            color=COLORS[ctrl], marker=MARKERS[ctrl], label=LABELS[ctrl]
        )
        if len(seeds) > 1:
            std_c = sub["chat_std"].fillna(0)
            ax2.fill_between(
                sub["Sponge_Rate"],
                np.maximum(0, sub["chat_mean"] - std_c),
                sub["chat_mean"] + std_c,
                color=COLORS[ctrl], alpha=0.15
            )

    ax1.set_xlabel("Sponge Attack Intensity (decoys / min in Email)")
    ax1.set_ylabel("Critical Asset Recall (%)")
    ax1.set_title("(a) Detection Resilience on Identity & Endpoint")
    ax1.set_ylim(0, 105)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Sponge Attack Intensity (decoys / min in Email)")
    ax2.set_ylabel("Regime Switches / 24h (Chattering)")
    ax2.set_title("(b) Operational Stability (Hysteresis Effect)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Légende partagée centrée au-dessus des deux panneaux
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), frameon=False)
    plt.tight_layout()

    fig.savefig(out_dir / "fig2_sponge_resilience.pdf")
    fig.savefig(out_dir / "fig2_sponge_resilience.png")
    plt.close(fig)
    print(f"          -> Figure sauvegardée : {out_dir / 'fig2_sponge_resilience.pdf'}")


# =============================================================================
# POINT D'ENTRÉE PRINCIPAL
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready plots for Security Rhythm")
    parser.add_argument("--mode", choices=["synthetic", "guide"], default="synthetic")
    parser.add_argument("--steps", type=int, default=1440, help="Pas de temps (mode synthétique)")
    parser.add_argument("--budget", type=float, default=0.20, help="Ratio budgétaire (ex: 0.20)")
    parser.add_argument("--V-fixed", type=float, default=25.0, help="Valeur de V pour le test Sponge")
    parser.add_argument("--seeds", type=int, default=5, help="Nombre de graines aléatoires")
    args = parser.parse_args()

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    seed_list = [42 + i for i in range(args.seeds)]

    v_values = [1, 5, 15, 35, 75, 150]
    sponge_rates = [0, 10, 20, 35, 50]

    run_v_sweep(args.mode, args.steps, args.budget, v_values, seed_list, out_dir)
    run_sponge_sweep(args.mode, args.steps, args.budget, args.V_fixed, sponge_rates, seed_list, out_dir)
    print("\n[OK] Toutes les figures et données brutes ont été générées dans results/.")


if __name__ == "__main__":
    main()
import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURATION DES AGENTS IA ET ZONES PAR DÉFAUT
# =============================================================================
AGENTS = {
    "Triage": {
        "cost": 0.10, "mu": 5, "latency": 5.0, "eta": 0.72, "n_max": 10,
        "periods": {0: 999999, 1: 999999, 2: 999999},  # Pas de tâche planifiée
    },
    "Investigation": {
        "cost": 0.50, "mu": 2, "latency": 45.0, "eta": 0.94, "n_max": 5,
        "periods": {0: 999999, 1: 999999, 2: 999999},
    },
    "ThreatHunt": {
        "cost": 1.00, "mu": 1, "latency": 180.0, "eta": 0.88, "n_max": 2,
        "periods": {0: 60, 1: 30, 2: 15},  # Rythme Scheduled adapté au régime r_t
    },
}

DEFAULT_ZONES = {
    "Identity":   {"omega": 1.00, "beta": 0.24, "base_rate": 1.2, "delay_mu": np.log(30),  "delay_sigma": 0.6},
    "Endpoint":   {"omega": 0.90, "beta": 0.22, "base_rate": 2.0, "delay_mu": np.log(120), "delay_sigma": 1.3},
    "Data_DB":    {"omega": 0.85, "beta": 0.20, "base_rate": 0.8, "delay_mu": np.log(60),  "delay_sigma": 0.8},
    "Cloud_SaaS": {"omega": 0.70, "beta": 0.17, "base_rate": 1.5, "delay_mu": np.log(600), "delay_sigma": 0.6},
    "Network":    {"omega": 0.40, "beta": 0.10, "base_rate": 3.0, "delay_mu": np.log(20),  "delay_sigma": 0.5},
    "Email":      {"omega": 0.25, "beta": 0.07, "base_rate": 3.5, "delay_mu": np.log(45),  "delay_sigma": 0.6},
}


@dataclass
class Alert:
    alert_id: int
    incident_id: int
    zone: str
    omega_z: float
    t_event_sec: float
    t_ingest_sec: float
    step_t: int
    score_x: float
    is_tp: int


# =============================================================================
# 1. CHARGEMENT DES TRACES (GUIDE OU SYNTHÉTIQUE CALIBRÉ)
# =============================================================================
def generate_synthetic_dataset(n_steps: int = 1440, step_sec: int = 60, seed: int = 42):
    """Génère 24h (par défaut) de trafic SOC heavy-tailed + incidents TP + pool de leurres."""
    rng = np.random.default_rng(seed)
    alerts: List[Alert] = []
    alert_counter = 1
    incident_counter = 1

    # 1) Bruit de fond (FalsePositive / BenignPositive) avec rafales aléatoires
    for step_t in range(n_steps):
        burst_mult = 3.0 if rng.random() < 0.03 else 1.0  # Rafales heavy-tailed
        for z, cfg in DEFAULT_ZONES.items():
            n_fp = rng.poisson(cfg["base_rate"] * burst_mult)
            for _ in range(n_fp):
                t_event = step_t * step_sec + rng.uniform(0, step_sec)
                delay = float(np.clip(rng.lognormal(cfg["delay_mu"], cfg["delay_sigma"]), 1.0, 7200.0))
                t_ingest = t_event + delay
                ingest_step = int(t_ingest // step_sec)
                if ingest_step >= n_steps:
                    continue
                # Score FP tiré d'une Beta asymétrique (quelques FP ont un score élevé)
                score = float(rng.beta(1.5, 6.0))
                alerts.append(Alert(
                    alert_id=alert_counter, incident_id=-alert_counter, zone=z,
                    omega_z=cfg["omega"], t_event_sec=t_event, t_ingest_sec=t_ingest,
                    step_t=ingest_step, score_x=score, is_tp=0
                ))
                alert_counter += 1

    # 2) Injection de 60 vrais incidents (TruePositive) répartis sur la fenêtre
    zone_names = list(DEFAULT_ZONES.keys())
    zone_probs = np.array([0.28, 0.25, 0.17, 0.15, 0.08, 0.07])  # Plus fréquents sur actifs critiques
    for _ in range(60):
        z = str(rng.choice(zone_names, p=zone_probs))
        cfg = DEFAULT_ZONES[z]
        start_step = int(rng.integers(30, max(31, n_steps - 60)))
        n_alerts_in_inc = int(rng.integers(2, 6))  # 2 à 5 alertes par incident
        inc_id = incident_counter
        incident_counter += 1

        for k in range(n_alerts_in_inc):
            t_event = (start_step + k * rng.integers(1, 4)) * step_sec + rng.uniform(0, step_sec)
            delay = float(np.clip(rng.lognormal(cfg["delay_mu"], cfg["delay_sigma"]), 1.0, 3600.0))
            t_ingest = t_event + delay
            ingest_step = int(t_ingest // step_sec)
            if ingest_step >= n_steps:
                continue
            # Les TP ont des scores élevés mais pas tous au-dessus du seuil réflexe (0.985)
            score = float(np.clip(rng.beta(7.0, 2.2), 0.35, 0.975))
            alerts.append(Alert(
                alert_id=alert_counter, incident_id=inc_id, zone=z,
                omega_z=cfg["omega"], t_event_sec=t_event, t_ingest_sec=t_ingest,
                step_t=ingest_step, score_x=score, is_tp=1
            ))
            alert_counter += 1

    # 3) Pool de leurres crédibles (Top-5% FP, scores entre 0.78 et 0.95)
    decoy_scores = rng.uniform(0.78, 0.95, size=500).tolist()

    metadata = {
        "step_seconds": step_sec,
        "eval_steps": n_steps,
        "zones": zone_names,
        "omega_z": {z: cfg["omega"] for z, cfg in DEFAULT_ZONES.items()},
        "beta_z": {z: cfg["beta"] for z, cfg in DEFAULT_ZONES.items()},
        "theta_up": [0.72, 0.88],
        "theta_down": [0.0, 0.55, 0.74],
        "theta_crit": 0.985,
    }
    return alerts, decoy_scores, metadata


def load_guide_dataset(sim_dir: Path):
    """Charge les traces réelles générées par src/prepare_guide_traces.py."""
    with open(sim_dir / "calibration_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    alerts_df = pd.read_parquet(sim_dir / "alerts_eval.parquet")
    decoy_df = pd.read_parquet(sim_dir / "decoy_pool.parquet")

    alerts = [
        Alert(
            alert_id=int(r.AlertId), incident_id=int(r.IncidentId), zone=str(r.zone),
            omega_z=float(r.omega_z), t_event_sec=float(r.t_event_sec),
            t_ingest_sec=float(r.t_ingest_sec), step_t=int(r.step_t),
            score_x=float(r.score_x), is_tp=int(r.is_tp)
        )
        for r in alerts_df.itertuples(index=False)
    ]
    decoy_scores = decoy_df["score_x"].astype(float).tolist()
    return alerts, decoy_scores, metadata


# =============================================================================
# 2. INJECTION DE LA SPONGE ATTACK (DECOY FLOODING)
# =============================================================================
def inject_sponge_attack(
    base_alerts: List[Alert],
    decoy_scores: List[float],
    metadata: dict,
    decoy_zone: str = "Email",
    target_zones: Tuple[str, ...] = ("Identity", "Endpoint"),
    flood_rate_per_step: int = 25,
    seed: int = 123,
) -> List[Alert]:
    """
    Injecte un flux massif de leurres crédibles dans `decoy_zone` 15 min avant
    chaque incident critique survenu dans `target_zones`.
    """
    rng = np.random.default_rng(seed)
    step_sec = metadata["step_seconds"]
    n_steps = metadata["eval_steps"]
    omega_decoy = metadata["omega_z"][decoy_zone]

    # Repérer le premier pas de chaque incident TP critique
    target_starts: Dict[int, int] = {}
    for a in base_alerts:
        if a.is_tp == 1 and a.zone in target_zones:
            if a.incident_id not in target_starts or a.step_t < target_starts[a.incident_id]:
                target_starts[a.incident_id] = a.step_t

    # Construire les pas de temps couverts par l'attaque Sponge
    attack_steps = set()
    for start_t in target_starts.values():
        for t in range(max(0, start_t - 15), min(n_steps, start_t + 15)):
            attack_steps.add(t)

    attacked_alerts = list(base_alerts)
    next_id = max(a.alert_id for a in base_alerts) + 1

    for t in sorted(attack_steps):
        for _ in range(flood_rate_per_step):
            score = float(rng.choice(decoy_scores))
            t_ev = t * step_sec + rng.uniform(0, step_sec)
            attacked_alerts.append(Alert(
                alert_id=next_id, incident_id=-next_id, zone=decoy_zone,
                omega_z=omega_decoy, t_event_sec=t_ev, t_ingest_sec=t_ev + 5.0,
                step_t=t, score_x=score, is_tp=0
            ))
            next_id += 1

    return attacked_alerts


# =============================================================================
# 3. MOTEUR DE SIMULATION ÉVÉNEMENTIELLE & CONTRÔLEURS
# =============================================================================
def run_simulation(
    alerts: List[Alert],
    metadata: dict,
    controller_name: str,
    budget_ratio: float = 0.25,
    V: float = 25.0,
    tau_dwell: int = 5,
    age_alpha: float = 0.25,
    seed: int = 42,
) -> dict:
    """
    Exécute la simulation pour un contrôleur donné :
      - 'FIFO'            : SOAR événementiel classique (ordre d'arrivée)
      - 'Adaptive_Naive'  : Lyapunov sans cloisonnement H_{z,t} ni hystérésis
      - 'Security_Rhythm' : Lyapunov complet (H_{z,t} + beta_z + hystérésis + âge)
    """
    rng = np.random.default_rng(seed)
    zones = metadata["zones"]
    omega = metadata["omega_z"]
    beta = metadata["beta_z"]
    step_sec = metadata["step_seconds"]
    n_steps = metadata["eval_steps"]
    theta_up = metadata["theta_up"]
    theta_down = metadata["theta_down"]
    theta_crit = metadata["theta_crit"]

    # Indexation des arrivées par pas de temps t
    arrivals_by_step: Dict[int, List[Alert]] = defaultdict(list)
    tp_incidents_meta: Dict[int, Tuple[str, float, float]] = {}  # id -> (zone, omega, first_t_event)

    for a in alerts:
        arrivals_by_step[a.step_t].append(a)
        if a.is_tp == 1:
            if a.incident_id not in tp_incidents_meta or a.t_event_sec < tp_incidents_meta[a.incident_id][2]:
                tp_incidents_meta[a.incident_id] = (a.zone, a.omega_z, a.t_event_sec)

    # Calibration du budget rho par pas de temps (basé sur le coût d'investigation total hors attaque)
    # On calcule la charge moyenne par pas
    avg_alerts_per_step = len(alerts) / max(1, n_steps)
    cost_full_inv_per_step = (avg_alerts_per_step / AGENTS["Investigation"]["mu"]) * AGENTS["Investigation"]["cost"]
    rho = max(0.5, budget_ratio * cost_full_inv_per_step)
    B_max = 10.0 * rho

    # État des files et variables de contrôle
    queues: Dict[str, List[Alert]] = {z: [] for z in zones}
    fifo_global_queue: List[Alert] = []
    H = {z: 0.0 for z in zones}     # Files virtuelles anti-Sponge par zone
    Y = 0.0                         # File virtuelle budget global
    b = B_max                       # Token bucket physique
    r = 0                           # Régime opérationnel courant (0, 1, 2)
    last_regime_change = -tau_dwell

    # Suivi des métriques
    resolved_incidents: Dict[int, float] = {}  # incident_id -> mttd_sec
    regime_switches = 0
    queue_sizes_history = []
    step_latencies_ms = []

    for t in range(n_steps):
        current_sec = (t + 1) * step_sec

        # ---------------------------------------------------------------------
        # 1. CONTINUOUS RHYTHM : Ingestion & confinement réflexe (ms)
        # ---------------------------------------------------------------------
        step_x = {z: 0.0 for z in zones}
        for a in arrivals_by_step.get(t, []):
            # Purge causale : ignorer les alertes d'un incident déjà résolu
            if a.is_tp == 1 and a.incident_id in resolved_incidents:
                continue

            if a.score_x > step_x[a.zone]:
                step_x[a.zone] = a.score_x

            # Confinement réflexe déterministe sur menace critique évidente
            if a.score_x >= theta_crit:
                if a.is_tp == 1 and a.incident_id not in resolved_incidents:
                    resolved_incidents[a.incident_id] = max(1.0, a.t_ingest_sec - a.t_event_sec + 1.0)
                continue

            if controller_name == "FIFO":
                fifo_global_queue.append(a)
            else:
                queues[a.zone].append(a)

        t_ctrl_start = time.perf_counter()

        # ---------------------------------------------------------------------
        # 2. DÉCISION D'ALLOCATION SELON LE CONTRÔLEUR
        # ---------------------------------------------------------------------
        total_cost = 0.0
        cost_by_zone = {z: 0.0 for z in zones}

        if controller_name == "FIFO":
            # Bascule régime naïve pour comparer le chattering
            max_x = max(step_x.values())
            new_r = 2 if max_x >= theta_up[1] else (1 if max_x >= theta_up[0] else 0)
            if new_r != r:
                regime_switches += 1
                r = new_r

            # Traitement FIFO strict : Agent Investigation puis Triage jusqu'à épuisement de b
            rem_b = b
            for ag_name in ("Investigation", "Triage"):
                ag = AGENTS[ag_name]
                cap = ag["n_max"]
                while cap > 0 and rem_b >= ag["cost"] and fifo_global_queue:
                    batch = fifo_global_queue[:ag["mu"]]
                    fifo_global_queue = fifo_global_queue[ag["mu"]:]
                    rem_b -= ag["cost"]
                    total_cost += ag["cost"]
                    cap -= 1
                    for al in batch:
                        if al.is_tp == 1 and al.incident_id not in resolved_incidents:
                            if rng.random() < ag["eta"]:
                                mttd = max(1.0, (current_sec + ag["latency"]) - tp_incidents_meta[al.incident_id][2])
                                resolved_incidents[al.incident_id] = mttd

            queue_sizes_history.append(len(fifo_global_queue))

        else:
            # --- Mise à jour du régime r_t ---
            max_x = max(step_x.values())
            if controller_name == "Security_Rhythm":
                # Hystérésis + Dwell Time
                if (t - last_regime_change) >= tau_dwell:
                    if r < 2 and max_x >= theta_up[r]:
                        r += 1
                        last_regime_change = t
                        regime_switches += 1
                    elif r > 0 and max_x <= theta_down[r]:
                        r -= 1
                        last_regime_change = t
                        regime_switches += 1
            else:
                # Adaptive_Naive : pas d'hystérésis ni de dwell time
                new_r = 2 if max_x >= theta_up[1] else (1 if max_x >= theta_up[0] else 0)
                if new_r != r:
                    regime_switches += 1
                    r = new_r

            # --- Calcul de la taille de file Q_z (pondérée par l'âge pour Security_Rhythm) ---
            Q_val = {}
            x_eff = {}
            for z in zones:
                # Purge causale en file
                queues[z] = [al for al in queues[z] if not (al.is_tp == 1 and al.incident_id in resolved_incidents)]
                if controller_name == "Security_Rhythm":
                    Q_val[z] = sum(1.0 + age_alpha * max(0.0, current_sec - al.t_event_sec) / 3600.0 for al in queues[z])
                else:
                    Q_val[z] = float(len(queues[z]))
                x_eff[z] = max((al.score_x for al in queues[z]), default=step_x[z])

            # --- Initialisation des budgets disponibles au pas t ---
            n_alloc = {(j, z): 0 for j in AGENTS for z in zones}
            rem_b_global = b
            rem_b_zone = {
                z: (beta[z] * b if controller_name == "Security_Rhythm" else b)
                for z in zones
            }
            rem_cap = {j: AGENTS[j]["n_max"] for j in AGENTS}

            # --- SCHEDULED RHYTHM (plancher périodique ThreatHunt) ---
            for j, ag in AGENTS.items():
                period = ag["periods"][r]
                if t % period == 0:
                    for z in zones:
                        if ag["cost"] <= rem_b_zone[z] and ag["cost"] <= rem_b_global and rem_cap[j] >= 1:
                            n_alloc[(j, z)] += 1
                            rem_b_zone[z] -= ag["cost"]
                            rem_b_global -= ag["cost"]
                            rem_cap[j] -= 1

            # --- ADAPTIVE RHYTHM : Lyapunov Drift-plus-Penalty ---
            candidates = []
            for z in zones:
                if not queues[z]:
                    continue
                for j, ag in AGENTS.items():
                    if j == "ThreatHunt":
                        continue  # Réservé au plancher Scheduled
                    utility = omega[z] * x_eff[z] * ag["eta"]
                    virtual_brake = ag["cost"] * (Y + (H[z] if controller_name == "Security_Rhythm" else 0.0))
                    phi = (Q_val[z] * ag["mu"]) + (V * utility) - virtual_brake
                    if phi > 0:
                        candidates.append((phi / ag["cost"], j, z))

            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, j, z in candidates:
                ag = AGENTS[j]
                if rem_cap[j] <= 0 or rem_b_global < ag["cost"] or rem_b_zone[z] < ag["cost"]:
                    continue
                already_served = sum(AGENTS[k]["mu"] * n_alloc[(k, z)] for k in AGENTS)
                needed_alerts = max(0, len(queues[z]) - already_served)
                if needed_alerts == 0:
                    continue
                max_by_queue = math.ceil(needed_alerts / ag["mu"])
                max_by_zone = int(rem_b_zone[z] // ag["cost"])
                max_by_global = int(rem_b_global // ag["cost"])
                k_alloc = min(rem_cap[j], max_by_zone, max_by_global, max_by_queue)

                if k_alloc > 0:
                    n_alloc[(j, z)] += k_alloc
                    c_add = k_alloc * ag["cost"]
                    rem_b_zone[z] -= c_add
                    rem_b_global -= c_add
                    rem_cap[j] -= k_alloc

            # --- Exécution des agents (couche Micro : tri par score_x décroissant) ---
            for z in zones:
                if queues[z]:
                    queues[z].sort(key=lambda al: al.score_x, reverse=True)
                for j in ("Investigation", "Triage", "ThreatHunt"):
                    count = n_alloc[(j, z)]
                    if count == 0:
                        continue
                    ag = AGENTS[j]
                    cost_z_j = count * ag["cost"]
                    cost_by_zone[z] += cost_z_j
                    total_cost += cost_z_j

                    n_to_pop = count * ag["mu"]
                    batch = queues[z][:n_to_pop]
                    queues[z] = queues[z][n_to_pop:]
                    for al in batch:
                        if al.is_tp == 1 and al.incident_id not in resolved_incidents:
                            if rng.random() < ag["eta"]:
                                mttd = max(1.0, (current_sec + ag["latency"]) - tp_incidents_meta[al.incident_id][2])
                                resolved_incidents[al.incident_id] = mttd

            # --- Mise à jour des files virtuelles (Y_t, H_{z,t}) ---
            Y = max(0.0, Y + total_cost - rho)
            if controller_name == "Security_Rhythm":
                for z in zones:
                    H[z] = max(0.0, H[z] + cost_by_zone[z] - beta[z] * rho)

            queue_sizes_history.append(sum(len(queues[z]) for z in zones))

        # Mise à jour du réservoir physique b_t
        b = min(B_max, max(0.0, b + rho - total_cost))
        step_latencies_ms.append((time.perf_counter() - t_ctrl_start) * 1000.0)

    # =========================================================================
    # 4. CALCUL DES MÉTRIQUES FINALES
    # =========================================================================
    total_weight = sum(meta[1] for meta in tp_incidents_meta.values())
    detected_weight = sum(
        tp_incidents_meta[inc_id][1] for inc_id in resolved_incidents if inc_id in tp_incidents_meta
    )
    weighted_recall = (detected_weight / total_weight) if total_weight > 0 else 0.0

    # Recall spécifique sur les zones critiques ciblées (Identity, Endpoint)
    crit_ids = [i for i, m in tp_incidents_meta.items() if m[0] in ("Identity", "Endpoint")]
    crit_detected = sum(1 for i in crit_ids if i in resolved_incidents)
    crit_recall = (crit_detected / len(crit_ids)) if crit_ids else 0.0

    mttd_vals = list(resolved_incidents.values())
    mttd_med = float(np.median(mttd_vals)) if mttd_vals else float("nan")
    mttd_p95 = float(np.percentile(mttd_vals, 95)) if mttd_vals else float("nan")
    chattering_24h = regime_switches * (86400.0 / (n_steps * step_sec))

    return {
        "Controller": controller_name,
        "Weighted_Recall": round(weighted_recall * 100.0, 2),
        "Critical_Recall": round(crit_recall * 100.0, 2),
        "MTTD_Median_s": round(mttd_med, 1),
        "MTTD_P95_s": round(mttd_p95, 1),
        "Chattering_24h": round(chattering_24h, 1),
        "Queue_P99": int(np.percentile(queue_sizes_history, 99)),
        "Ctrl_Latency_ms": round(float(np.mean(step_latencies_ms)), 3),
    }


# =============================================================================
# 5. EXÉCUTION DU BENCHMARK COMPLET (NOMINAL VS SPONGE ATTACK)
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Security Rhythm SOC Benchmark Simulator")
    parser.add_argument("--mode", choices=["synthetic", "guide"], default="synthetic")
    parser.add_argument("--steps", type=int, default=1440, help="Nombre de pas (mode synthétique, 1440 = 24h)")
    parser.add_argument("--budget", type=float, default=0.20, help="Ratio de budget tokens (ex: 0.15, 0.25, 0.40)")
    parser.add_argument("--V", type=float, default=25.0, help="Paramètre Lyapunov V")
    parser.add_argument("--sponge-rate", type=int, default=25, help="Leurres/min injectés dans Email")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sim_dir = Path("sim_inputs")
    if args.mode == "guide" and (sim_dir / "alerts_eval.parquet").exists():
        print("[Info] Chargement des traces Microsoft GUIDE depuis sim_inputs/...")
        base_alerts, decoy_scores, metadata = load_guide_dataset(sim_dir)
    else:
        print(f"[Info] Mode synthétique calibré ({args.steps} pas, budget={int(args.budget*100)}%)...")
        base_alerts, decoy_scores, metadata = generate_synthetic_dataset(
            n_steps=args.steps, seed=args.seed
        )

    sponge_alerts = inject_sponge_attack(
        base_alerts, decoy_scores, metadata,
        decoy_zone="Email", target_zones=("Identity", "Endpoint"),
        flood_rate_per_step=args.sponge_rate, seed=args.seed + 1
    )

    controllers = ["FIFO", "Adaptive_Naive", "Security_Rhythm"]
    rows = []

    for scenario_name, dataset in [("Nominal", base_alerts), ("Sponge_Attack", sponge_alerts)]:
        for ctrl in controllers:
            res = run_simulation(
                dataset, metadata, controller_name=ctrl,
                budget_ratio=args.budget, V=args.V, seed=args.seed
            )
            res["Scenario"] = scenario_name
            rows.append(res)

    df = pd.DataFrame(rows)

    # Calcul du Adversarial Recall Drop (Delta R_adv) sur les zones critiques
    nom = df[df["Scenario"] == "Nominal"].set_index("Controller")["Critical_Recall"]
    spg = df[df["Scenario"] == "Sponge_Attack"].set_index("Controller")["Critical_Recall"]
    drop_df = pd.DataFrame({
        "Nominal_Crit_Recall_%": nom,
        "Sponge_Crit_Recall_%": spg,
        "Adversarial_Drop_pts": (nom - spg).round(2),
    })

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    print("\n=== RÉSULTATS DU BENCHMARK SECURITY RHYTHM ===")
    cols = ["Scenario", "Controller", "Weighted_Recall", "Critical_Recall",
            "MTTD_Median_s", "MTTD_P95_s", "Chattering_24h", "Queue_P99", "Ctrl_Latency_ms"]
    print(df[cols].to_string(index=False))

    print("\n=== RÉSILIENCE AUX SPONGE ATTACKS (ZONES CRITIQUES : IDENTITY / ENDPOINT) ===")
    print(drop_df.to_string())
    print(f"\n[OK] Résultats sauvegardés dans {out_dir / 'benchmark_summary.csv'}")


if __name__ == "__main__":
    main()
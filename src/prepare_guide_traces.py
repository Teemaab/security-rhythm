import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

# =============================================================================
# CONFIGURATION GLOBALE
# =============================================================================
GUIDE_CSV_PATH = Path("GUIDE_Train.csv")
OUTPUT_DIR = Path("sim_inputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K_ORGS = 10            # Nombre d'organisations les plus actives retenues
STEP_SECONDS = 60          # Granularité Delta_t = 60 secondes
CALIB_DAYS = 7             # Jours 0..6 : calibration + entraînement LightGBM
EVAL_DAYS = 7              # Jours 7..13 : traces d'évaluation du contrôleur
RANDOM_SEED = 42

# Colonnes strictement nécessaires (évite de charger les ~45 colonnes en RAM)
USE_COLS = [
    "OrgId", "IncidentId", "AlertId", "Timestamp",
    "DetectorId", "AlertTitle", "Category", "MitreTechniques",
    "IncidentGrade", "EntityType", "EvidenceRole",
    "SuspicionLevel", "LastVerdict", "OSFamily", "CountryCode"
]

# Criticité métier omega_z et paramètres log-normaux du délai d'ingestion delta_e (sec)
# (mu_ln, sigma_ln) -> médiane = exp(mu_ln)
ZONE_CONFIG = {
    "Identity":   {"omega": 1.00, "delay_mu": np.log(30),  "delay_sigma": 0.6},
    "Endpoint":   {"omega": 0.90, "delay_mu": np.log(120), "delay_sigma": 1.5}, # Queue lourde (postes hors-ligne)
    "Data_DB":    {"omega": 0.85, "delay_mu": np.log(60),  "delay_sigma": 0.8},
    "Cloud_SaaS": {"omega": 0.70, "delay_mu": np.log(900), "delay_sigma": 0.7}, # ~15 min médiane (CloudTrail/SaaS)
    "Network":    {"omega": 0.40, "delay_mu": np.log(20),  "delay_sigma": 0.5},
    "Email":      {"omega": 0.25, "delay_mu": np.log(45),  "delay_sigma": 0.6},
}

# Mapping EntityType (Microsoft GUIDE) -> 6 zones fonctionnelles Z
ENTITY_TO_ZONE = {
    # Identity
    "User": "Identity", "SecurityGroup": "Identity", "OAuthApplication": "Identity",
    "CloudLogonRequest": "Identity", "CloudLogonSession": "Identity",
    # Endpoint
    "Machine": "Endpoint", "Process": "Endpoint", "File": "Endpoint",
    "RegistryKey": "Endpoint", "RegistryValue": "Endpoint",
    # Cloud / SaaS
    "CloudApplication": "Cloud_SaaS", "AzureResource": "Cloud_SaaS",
    "KubernetesCluster": "Cloud_SaaS", "KubernetesNamespace": "Cloud_SaaS",
    "Container": "Cloud_SaaS", "ContainerImage": "Cloud_SaaS",
    # Network
    "Ip": "Network", "Url": "Network", "Nic": "Network", "Dns": "Network",
    # Email
    "MailMessage": "Email", "MailCluster": "Email", "Mailbox": "Email",
    "MailboxConfiguration": "Email",
    # Data / DB
    "Blob": "Data_DB", "BlobContainer": "Data_DB", "AmazonResource": "Data_DB",
    "GenericEntity": "Data_DB",
}


# =============================================================================
# 1. CHARGEMENT ET AGRÉGATION AU NIVEAU ALERTE
# =============================================================================
def load_and_aggregate_alerts(csv_path: Path) -> pd.DataFrame:
    print("[1/6] Chargement de GUIDE_Train.csv...")
    dtypes = {
        "OrgId": "int32",
        "IncidentId": "int32",
        "AlertId": "int32",
        "DetectorId": "int32",
        "AlertTitle": "int32",
        "Category": "category",
        "EntityType": "category",
        "EvidenceRole": "category",
        "IncidentGrade": "category",
        "SuspicionLevel": "category",
        "LastVerdict": "category",
        "OSFamily": "float32",
        "CountryCode": "float32",
    }
    df = pd.read_csv(csv_path, usecols=USE_COLS, dtype=dtypes)
    df = df.dropna(subset=["IncidentGrade", "Timestamp"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["Timestamp"])

    # Sélection de la fenêtre continue de 14 jours la plus dense
    df["date"] = df["Timestamp"].dt.floor("D")
    daily_counts = df.groupby("date")["AlertId"].nunique().sort_index()
    window_sums = daily_counts.rolling(CALIB_DAYS + EVAL_DAYS).sum()
    end_date = window_sums.idxmax()
    start_date = end_date - pd.Timedelta(days=CALIB_DAYS + EVAL_DAYS - 1)
    df = df[(df["Timestamp"] >= start_date) & (df["Timestamp"] < end_date + pd.Timedelta(days=1))]

    # Filtrage sur les TOP_K_ORGS les plus actives sur cette fenêtre
    top_orgs = df.groupby("OrgId")["AlertId"].nunique().nlargest(TOP_K_ORGS).index
    df = df[df["OrgId"].isin(top_orgs)].copy()

    # Mapping vers les zones Z (EntityType en priorité, repli sur Network)
    df["zone"] = df["EntityType"].astype(str).map(ENTITY_TO_ZONE).fillna("Network")
    df["has_mitre"] = df["MitreTechniques"].notna().astype("int8")
    df["is_impacted"] = (df["EvidenceRole"].astype(str) == "Impacted").astype("int8")

    print("[2/6] Agrégation des preuves au niveau AlertId...")
    # Une alerte regroupe plusieurs preuves : on agrège sans utiliser IncidentGrade comme feature
    alerts = df.groupby(["OrgId", "IncidentId", "AlertId"], as_index=False).agg(
        t_event=("Timestamp", "min"),
        zone=("zone", lambda s: s.mode().iat[0]),
        DetectorId=("DetectorId", "first"),
        AlertTitle=("AlertTitle", "first"),
        Category=("Category", "first"),
        IncidentGrade=("IncidentGrade", "first"),
        SuspicionLevel=("SuspicionLevel", "first"),
        LastVerdict=("LastVerdict", "first"),
        OSFamily=("OSFamily", "first"),
        CountryCode=("CountryCode", "first"),
        evidence_count=("EntityType", "size"),
        n_unique_entities=("EntityType", "nunique"),
        has_mitre=("has_mitre", "max"),
        impacted_ratio=("is_impacted", "mean"),
    )

    alerts = alerts.sort_values("t_event").reset_index(drop=True)
    alerts["is_tp"] = (alerts["IncidentGrade"].astype(str) == "TruePositive").astype("int8")
    alerts["hour"] = alerts["t_event"].dt.hour.astype("int8")
    alerts["dayofweek"] = alerts["t_event"].dt.dayofweek.astype("int8")
    alerts["omega_z"] = alerts["zone"].map(lambda z: ZONE_CONFIG[z]["omega"]).astype("float32")

    return alerts, start_date


# =============================================================================
# 2. SPLIT CHRONOLOGIQUE STRICT ET ENTRAÎNEMENT DU SCOREUR RAPIDE (LightGBM)
# =============================================================================
def train_fast_loop_scorer(alerts: pd.DataFrame, start_date: pd.Timestamp):
    print("[3/6] Split chronologique (7j calibration / 7j évaluation) & LightGBM...")
    split_ts = start_date + pd.Timedelta(days=CALIB_DAYS)

    calib_df = alerts[alerts["t_event"] < split_ts].copy()
    eval_df = alerts[alerts["t_event"] >= split_ts].copy()

    cat_features = ["zone", "Category", "DetectorId", "AlertTitle", "SuspicionLevel", "LastVerdict"]
    num_features = ["evidence_count", "n_unique_entities", "has_mitre", "impacted_ratio",
                    "OSFamily", "CountryCode", "hour", "dayofweek"]
    feature_cols = cat_features + num_features

    # Encodage catégoriel aligné uniquement sur le vocabulaire de calibration
    for col in cat_features:
        calib_df[col] = calib_df[col].astype("category")
        eval_df[col] = pd.Categorical(eval_df[col], categories=calib_df[col].cat.categories)

    X_cal, y_cal = calib_df[feature_cols], calib_df["is_tp"]
    X_eval, y_eval = eval_df[feature_cols], eval_df["is_tp"]

    # Validation interne sur le dernier jour de calibration pour l'early stopping
    val_cut = split_ts - pd.Timedelta(days=1)
    tr_mask = calib_df["t_event"] < val_cut
    va_mask = ~tr_mask

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_cal[tr_mask], y_cal[tr_mask],
        eval_set=[(X_cal[va_mask], y_cal[va_mask])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    calib_df["score_x"] = model.predict_proba(X_cal)[:, 1].astype("float32")
    eval_df["score_x"] = model.predict_proba(X_eval)[:, 1].astype("float32")

    auc = roc_auc_score(y_eval, eval_df["score_x"])
    ap = average_precision_score(y_eval, eval_df["score_x"])
    print(f"      -> Scoreur rapide (Eval) | ROC-AUC = {auc:.4f} | PR-AUC = {ap:.4f}")

    return calib_df, eval_df, split_ts


# =============================================================================
# 3. INJECTION DES DÉLAIS D'INGESTION (delta_e) ET DISCRÉTISATION EN PAS t
# =============================================================================
def inject_ingestion_delays(df: pd.DataFrame, t0: pd.Timestamp, seed: int) -> pd.DataFrame:
    print("[4/6] Injection des délais d'ingestion asynchrones (delta_e)...")
    rng = np.random.default_rng(seed)
    delays = np.zeros(len(df), dtype=np.float32)

    for z, cfg in ZONE_CONFIG.items():
        mask = (df["zone"] == z).values
        if mask.any():
            # Troncature à 4 heures (14400 s) pour rester réaliste
            d = rng.lognormal(mean=cfg["delay_mu"], sigma=cfg["delay_sigma"], size=mask.sum())
            delays[mask] = np.clip(d, 1.0, 14400.0)

    df["delta_e"] = delays
    df["t_event_sec"] = (df["t_event"] - t0).dt.total_seconds().astype("float64")
    df["t_ingest_sec"] = df["t_event_sec"] + df["delta_e"]
    df["step_t"] = (df["t_ingest_sec"] // STEP_SECONDS).astype("int32")

    # On ne garde que les alertes ingérées dans la fenêtre d'évaluation
    max_step = int((EVAL_DAYS * 86400) // STEP_SECONDS)
    df = df[(df["step_t"] >= 0) & (df["step_t"] < max_step)].copy()
    return df


# =============================================================================
# 4. CONSTRUCTION DES TRACES PAR PAS (A_{z,t}, x_{z,t}) ET RÉSERVE DE LEURRES
# =============================================================================
def build_step_traces_and_metadata(calib_df: pd.DataFrame, eval_df: pd.DataFrame):
    print("[5/6] Construction des agrégats (step_t, zone) et calibration des seuils...")
    # Agrégats par (step_t, zone) pour la boucle Macro (Lyapunov)
    # x_{z,t} = score de suspicion maximal (ou P90) des alertes arrivées dans la zone au pas t
    steps = eval_df.groupby(["step_t", "zone"], as_index=False, observed=True).agg(
        A_zt=("AlertId", "size"),
        x_zt=("score_x", "max"),
        mean_delta_e=("delta_e", "mean"),
        tp_arrivals=("is_tp", "sum"),
    )

    # Extraction des top-5 % faux positifs/bénins de CALIBRATION pour les Sponge Attacks
    fp_calib = calib_df[calib_df["is_tp"] == 0].copy()
    q95 = fp_calib["score_x"].quantile(0.95)
    decoy_pool = fp_calib[fp_calib["score_x"] >= q95][
        ["AlertId", "zone", "score_x", "omega_z"]
    ].reset_index(drop=True)

    # Calibration des seuils d'hystérésis et des quotas beta_z sur le split de calibration
    total_omega = sum(cfg["omega"] for cfg in ZONE_CONFIG.values())
    beta_z = {z: round(max(0.05, cfg["omega"] / total_omega), 4) for z, cfg in ZONE_CONFIG.items()}
    # Normalisation exacte pour sum(beta_z) == 1.0
    beta_sum = sum(beta_z.values())
    beta_z = {z: round(v / beta_sum, 4) for z, v in beta_z.items()}

    metadata = {
        "step_seconds": STEP_SECONDS,
        "eval_steps": int((EVAL_DAYS * 86400) // STEP_SECONDS),
        "zones": list(ZONE_CONFIG.keys()),
        "omega_z": {z: cfg["omega"] for z, cfg in ZONE_CONFIG.items()},
        "beta_z": beta_z,
        "theta_up": [
            float(calib_df["score_x"].quantile(0.90)),  # Nominal -> Vigilance
            float(calib_df["score_x"].quantile(0.98)),  # Vigilance -> Crise
        ],
        "theta_down": [
            0.0,
            float(calib_df["score_x"].quantile(0.80)),  # Vigilance -> Nominal
            float(calib_df["score_x"].quantile(0.92)),  # Crise -> Vigilance
        ],
        "theta_crit": float(calib_df["score_x"].quantile(0.998)),  # Boucle rapide déterministe
        "n_eval_alerts": int(len(eval_df)),
        "n_eval_tp_incidents": int(eval_df[eval_df["is_tp"] == 1]["IncidentId"].nunique()),
    }

    return steps, decoy_pool, metadata


# =============================================================================
# 5. EXPORT DES ARTEFACTS POUR LE SIMULATEUR
# =============================================================================
def main():
    alerts, start_date = load_and_aggregate_alerts(GUIDE_CSV_PATH)
    calib_df, eval_df, split_ts = train_fast_loop_scorer(alerts, start_date)
    eval_df = inject_ingestion_delays(eval_df, t0=split_ts, seed=RANDOM_SEED)
    steps_df, decoy_pool, metadata = build_step_traces_and_metadata(calib_df, eval_df)

    print("[6/6] Export des fichiers Parquet & JSON dans sim_inputs/...")
    eval_cols = [
        "OrgId", "IncidentId", "AlertId", "zone", "omega_z",
        "t_event_sec", "delta_e", "t_ingest_sec", "step_t", "score_x", "is_tp"
    ]
    eval_df[eval_cols].to_parquet(OUTPUT_DIR / "alerts_eval.parquet", index=False)
    steps_df.to_parquet(OUTPUT_DIR / "steps_eval.parquet", index=False)
    decoy_pool.to_parquet(OUTPUT_DIR / "decoy_pool.parquet", index=False)

    with open(OUTPUT_DIR / "calibration_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Terminé. {metadata['n_eval_alerts']} alertes ({metadata['n_eval_tp_incidents']} incidents TP) exportées.")


if __name__ == "__main__":
    main()
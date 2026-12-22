"""Central configuration for the NEXORA AI Platform."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
DATASET_CACHE_DIR = BASE_DIR / "dataset" / "cache"
SAVED_MODELS_DIR = BASE_DIR / "models" / "saved_models"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "nexora.db"

for _dir in (ASSETS_DIR, DATASET_CACHE_DIR, SAVED_MODELS_DIR, DATABASE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_NAME = "NEXORA"
APP_TITLE = "NEXORA – AI-Powered Energy Loss Intelligence Platform"
APP_SUBTITLE = (
    "Intelligent AT&C Loss Monitoring  |  Power Theft Detection  |  Feeder Risk Intelligence"
)
HACKATHON_NAME = "Odisha Energy Innovation Hackathon 2027"
PROBLEM_STATEMENT = "Problem Statement 3: AT&C Loss Reduction and Power Theft Detection"
TEAM_NAME = "NEXORA"

# ---------------------------------------------------------------------------
# Official Hackathon Dataset Manifest URL
# ---------------------------------------------------------------------------
DEFAULT_MANIFEST_URL = (
    "https://app.ideascore.online/api/public/downloads/m/"
    "eyJvIjoicGFuaWl0IiwiZiI6ImRzOmRsX2U4NWNjZDY4YWM0YiIsInAiOiJmZWVkIiwiZSI6"
    "MTc5ODU1MzQyOSwicyI6InJzbTphcHBsXzFjNTU4MTA5OTVlMjpvZGlzaGEtZW5lcmd5LWlu"
    "bm92YXRpb24taGFja2F0aG9uLTIwMjc6ZGxfZTg1Y2NkNjhhYzRiOjAifQ."
    "3xpUExjsyWKsmf6OViNM8JHwwLcY0tjXldH0HTDzuJ4"
)

# ---------------------------------------------------------------------------
# Enterprise Design Theme
# ---------------------------------------------------------------------------
COLORS = {
    "primary": "#142B55",
    "secondary": "#1E4C87",
    "accent": "#00B8D9",
    "background": "#F4F7FB",
    "card": "#FFFFFF",
    "text": "#1C2940",
    "muted": "#5E6E87",
    "border": "#D6E0EE",
    "success": "#16A36A",
    "warning": "#F4A62A",
    "danger": "#DC4545",
}

RISK_COLORS = {
    "HIGH RISK": COLORS["danger"],
    "MEDIUM RISK": COLORS["warning"],
    "LOW RISK": COLORS["success"],
}

ANOMALY_COLORS = {
    "HIGHLY SUSPICIOUS": COLORS["danger"],
    "SUSPICIOUS": COLORS["warning"],
    "NORMAL": COLORS["success"],
}

INSPECTION_STATUSES = [
    "Pending",
    "Scheduled",
    "In Progress",
    "Completed",
    "Verified Irregularity",
    "No Irregularity Found",
]

# ---------------------------------------------------------------------------
# Risk Scoring Default Weights (normalized dynamically to available indicators)
# ---------------------------------------------------------------------------
DEFAULT_RISK_WEIGHTS = {
    "atc_loss_pct": 0.28,
    "anomaly_score": 0.22,
    "theft_probability": 0.22,
    "historical_irregularity": 0.12,
    "consumption_deviation": 0.08,
    "collection_deficit": 0.08,
}

# Thresholds for risk & anomaly tiers
RISK_HIGH_THRESHOLD = 65.0
RISK_MEDIUM_THRESHOLD = 38.0
ANOMALY_HIGH_THRESHOLD = 75.0
ANOMALY_MEDIUM_THRESHOLD = 48.0

# ---------------------------------------------------------------------------
# Semantic Column Auto-Mapping Patterns
# Matches real dataset columns automatically without assuming exact names.
# ---------------------------------------------------------------------------
CANONICAL_FIELDS = {
    "feeder_id": {
        "label": "Feeder ID",
        "description": "Unique identifier for feeder, transformer, meter, or consumer account.",
        "patterns": [
            "feeder_id", "feederid", "feeder_code", "feedercode", "feeder_name",
            "feeder", "dt_id", "dtr_id", "transformer_id", "substation_feeder",
            "meter_id", "consumer_id", "account_id", "customer_id", "service_id",
            "node_id", "asset_id", "line_id", "circuit_id", "id",
        ],
    },
    "date": {
        "label": "Date / Period",
        "description": "Timestamp, billing month, or observation date.",
        "patterns": [
            "date", "billing_date", "bill_date", "reading_date", "timestamp",
            "month", "billing_month", "period", "year_month", "created_at",
            "datetime", "day", "time", "month_year",
        ],
    },
    "input_energy": {
        "label": "Input Energy (kWh / MU)",
        "description": "Energy supplied / injected into the feeder.",
        "patterns": [
            "input_energy", "energy_input", "input_kwh", "energy_supplied",
            "energy_sent", "supplied_energy", "input_units", "units_input",
            "in_kwh", "feeder_input", "total_input", "import_kwh", "input_mu",
            "consumption_kwh", "energy_in", "supplied_kwh", "sent_kwh",
        ],
    },
    "billed_energy": {
        "label": "Billed Energy (kWh / MU)",
        "description": "Energy billed to consumers downstream.",
        "patterns": [
            "billed_energy", "energy_billed", "billed_kwh", "billed_units",
            "units_billed", "sales_kwh", "energy_sold", "sold_energy",
            "out_kwh", "energy_out", "export_kwh", "billed_mu", "metered_kwh",
            "sales_mu", "consumed_billed",
        ],
    },
    "amount_billed": {
        "label": "Amount Billed (INR)",
        "description": "Total revenue / billing assessment issued.",
        "patterns": [
            "amount_billed", "billed_amount", "bill_amount", "billing_amount",
            "assessment", "revenue_billed", "demand_amount", "current_demand",
            "total_billed", "invoice_amount", "amount_assessed", "billed_amt",
            "amt_billed", "bill_amt", "billed_rs", "billed_inr",
        ],
    },
    "amount_collected": {
        "label": "Amount Collected (INR)",
        "description": "Actual revenue collected / realized.",
        "patterns": [
            "amount_collected", "collected_amount", "collection_amount",
            "collection", "revenue_collected", "realization", "amount_paid",
            "paid_amount", "total_collected", "receipt_amount", "amt_collected",
            "coll_amt", "collected_amt", "collected_rs", "collected_inr",
        ],
    },
    "billing_efficiency": {
        "label": "Billing Efficiency (precomputed)",
        "description": "Optional precomputed billing efficiency ratio or percentage.",
        "patterns": [
            "billing_efficiency", "billing_eff", "bill_eff", "be_pct",
        ],
    },
    "collection_efficiency": {
        "label": "Collection Efficiency (precomputed)",
        "description": "Optional precomputed collection efficiency ratio or percentage.",
        "patterns": [
            "collection_efficiency", "collection_eff", "coll_eff", "ce_pct",
        ],
    },
    "atc_loss": {
        "label": "AT&C Loss % (precomputed)",
        "description": "Optional precomputed AT&C loss percentage.",
        "patterns": [
            "atc_loss", "at_c_loss", "at&c_loss", "atc_loss_pct", "atc_pct",
            "loss_pct", "loss_percentage", "distribution_loss", "td_loss",
        ],
    },
    "target_label": {
        "label": "Target Label (Theft / Irregularity)",
        "description": "Binary or multi-class verified irregularity / theft label for supervised ML.",
        "patterns": [
            "theft", "is_theft", "power_theft", "theft_label", "theft_flag",
            "irregularity", "is_irregular", "irregularity_flag", "tamper",
            "tampered", "fraud", "is_fraud", "anomaly_label", "pilferage",
            "verified_theft", "outcome", "label", "target", "y", "class",
            "suspected_theft", "violation", "bypass", "hooking",
        ],
    },
    "historical_irregularity": {
        "label": "Historical Irregularities",
        "description": "Past count or rate of verified theft/tamper/irregularity events.",
        "patterns": [
            "historical_irregularit", "past_theft", "prior_irregularit",
            "prev_violation", "tamper_count", "alert_count", "history_count",
            "prior_cases", "past_cases", "irregularity_count", "theft_count",
            "past_anomaly", "prev_flags", "repeat_offender",
        ],
    },
    "region": {
        "label": "Zone / Division / Circle",
        "description": "Geographical or organizational DISCOM unit.",
        "patterns": [
            "circle", "division", "subdivision", "zone", "district", "region",
            "discom", "area", "section", "substation", "block", "location",
            "feeder_type", "category", "tariff_category",
        ],
    },
    "split": {
        "label": "Dataset Split Column",
        "description": "Optional column distinguishing train / validation / test records.",
        "patterns": ["split", "dataset_split", "partition", "set", "fold"],
    },
}

# Dataset splitting target (used when predefined partitions are absent)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

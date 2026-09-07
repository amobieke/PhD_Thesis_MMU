from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Config:
    # ── Federation ────────────────────────────────────────────────────────────
    NUM_CLIENTS: int = 50
    NUM_ROUNDS: int = 100

    # ── Local training ────────────────────────────────────────────────────────
    LOCAL_EPOCHS: int = 1
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.01
    MOMENTUM: float = 0.9

    # ── Battery model ─────────────────────────────────────────────────────────
    INITIAL_BATTERY_MIN: float = 0.4
    INITIAL_BATTERY_MAX: float = 1.0
    DRAIN_COEFFICIENT: float = 0.04   # energy cost per full-gradient round (ρ=1.0)
    DEAD_THRESHOLD: float = 0.05      # node excluded when Bi < this value

    # ── BWA-FL ────────────────────────────────────────────────────────────────
    COMPRESSION_THRESHOLD: float = 0.3   # θ: boundary for Critical/Low tiers

    # ── Reference dataset (for data quality estimation) ───────────────────────
    REF_SAMPLES_PER_CLASS: int = 100

    # ── Datasets ──────────────────────────────────────────────────────────────
    DATASET: str = "HAR"          # "HAR" or "ENERGY"
    DATA_DIR: str = "./data"
    DIRICHLET_ALPHA: float = 0.5  # Dirichlet concentration for HAR partitioning

    # ── Reproducibility ───────────────────────────────────────────────────────
    SEED: int = 42
    NUM_SEEDS: int = 3

    # ── Output directories ────────────────────────────────────────────────────
    RESULTS_DIR: str = "./results"
    FIGURES_DIR: str = "./figures"

    # ── Energy market experiment (European FL with Ember data) ────────────────
    # 10 EU countries as FL clients; battery tier reflects grid edge-sensor density
    # (higher renewable penetration → more distributed/remote sensors → lower battery)
    ENERGY_COUNTRIES: List[str] = field(default_factory=lambda: [
        "DE", "FR", "ES", "NL", "PL", "BE", "AT", "CH", "DK", "SE"
    ])
    # Initial battery [0,1] per country — fixed, not random
    # High (>0.8): conventional centralised grids, well-maintained sensors
    #              operating in dense urban/industrial zones (DE, FR, NL).
    # Medium (0.4–0.8): mixed infrastructure with moderate renewable penetration;
    #              sensors require periodic maintenance but are generally accessible
    #              (ES, BE, AT, CH).
    # Low (<0.4):  DK, SE — offshore wind (DK: ~55% wind share) and alpine/
    #              mountain hydro in geographically remote locations (SE: ~83%
    #              renewable). PL — forward-looking deployment scenario: Poland
    #              added ~1.8 GW of wind capacity in 2022, the fastest build rate
    #              in Europe, with rapid rural expansion across Pomerania and
    #              Masuria creating battery-constrained remote IoT sensors at
    #              increasing scale. The Low tier models this near-future
    #              infrastructure transition as Poland's grid decarbonises from
    #              coal toward distributed renewables.
    ENERGY_INITIAL_BATTERY: Dict[str, float] = field(default_factory=lambda: {
        "DE": 0.90, "FR": 0.88, "NL": 0.85,          # High tier
        "ES": 0.70, "BE": 0.65, "AT": 0.60, "CH": 0.55,  # Medium tier
        "PL": 0.35, "DK": 0.30, "SE": 0.25,          # Low tier
    })
    ENERGY_LOOKBACK: int = 168    # 7 days of hourly history
    ENERGY_HORIZON: int = 24      # 24 h ahead forecast
    # Approximate 2022 mean day-ahead prices (EUR/MWh) and std for synthetic fallback
    ENERGY_PRICE_PARAMS: Dict[str, tuple] = field(default_factory=lambda: {
        "DE": (180, 60), "FR": (195, 80), "ES": (175, 55),
        "NL": (185, 65), "PL": (145, 40), "BE": (190, 70),
        "AT": (180, 60), "CH": (170, 55), "DK": (160, 50),
        "SE": (130, 45),
    })
    ENERGY_ROUNDS: int = 60       # fewer rounds needed — energy experiment is lighter


CFG = Config()

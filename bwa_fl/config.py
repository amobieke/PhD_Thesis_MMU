from dataclasses import dataclass, field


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
    DATASET: str = "HAR"          # "HAR" or "FEMNIST"
    DATA_DIR: str = "./data"
    DIRICHLET_ALPHA: float = 0.5  # Dirichlet concentration for HAR partitioning

    # ── Reproducibility ───────────────────────────────────────────────────────
    SEED: int = 42
    NUM_SEEDS: int = 3

    # ── Output directories ────────────────────────────────────────────────────
    RESULTS_DIR: str = "./results"
    FIGURES_DIR: str = "./figures"


CFG = Config()

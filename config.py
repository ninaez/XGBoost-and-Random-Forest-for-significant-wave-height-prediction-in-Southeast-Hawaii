"""Pipeline configuration and constants."""
from pathlib import Path

RAW_CSV = Path("data/data_final.csv")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# Time boundaries
GRID_START = "2020-01-01 00:00"
GRID_END = "2024-12-31 23:00"
TRAIN_END = "2023-12-31 23:00"
TEST_START = "2024-01-01 00:00"

# Retained and dropped NDBC columns
VARS = ["WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "ATMP", "WTMP", "DEWP"]
DROP_COLS = ["PRES", "VIS", "TIDE", "MWD"]

# Variable-specific NDBC missing-value sentinels
MISSING_CODES = {
    "WDIR": 999.0, "WSPD": 99.0, "GST": 99.0,
    "WVHT": 99.0, "DPD": 99.0, "APD": 99.0,
    "ATMP": 999.0, "WTMP": 999.0, "DEWP": 999.0,
}

# Maximum missing variables permitted per hourly record
MAX_MISSING_PER_ROW = 1

# Reference block-MAD parameters
MAD_BLOCK_HOURS = 500
MAD_B = 1.4826
MAD_THRESHOLD = 3.0

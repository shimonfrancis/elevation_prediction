import os
from pathlib import Path

# Base working directory
BASE_DIR = Path(__file__).resolve().parent

# Data directories
DATA_DIR = BASE_DIR / "data"
GEDI_DIR = DATA_DIR / "gedi"
SENTINEL_DIR = DATA_DIR / "sentinel2"
MODEL_DIR = DATA_DIR / "models"
OUTPUT_DIR = DATA_DIR / "outputs"
LOG_DIR=BASE_DIR / "logs"

# Ensure directories exist
for folder in [DATA_DIR, GEDI_DIR, SENTINEL_DIR, MODEL_DIR, OUTPUT_DIR,LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Pilot Area of Interest (AOI) - HJ Andrews Experimental Forest, Oregon, USA
# This region has excellent high-density forest and abundant high-quality GEDI orbits
# Coordinates in EPSG:4326 (WGS 84) Bounding Box: [min_lon, min_lat, max_lon, max_lat]
PILOT_BBOX = [-122.3, 44.2, -122.1, 44.3]

# Target CRS for raster processing (UTM Zone 10N for Oregon region)
TARGET_CRS = "EPSG:32610"

# Target Year Range for annual maps
TARGET_YEARS = [2020]

# GEDI Configuration
GEDI_PRODUCT = "GEDI02_A"
GEDI_VERSION = "002"  # NASA GEDI L2A version 2

# Sentinel-2 Bands to extract (10m and 20m resolution bands)
# 10m bands: B02 (Blue), B03 (Green), B04 (Red), B08 (NIR)
# 20m bands: B05 (RedEdge 1), B06 (RedEdge 2), B07 (RedEdge 3), B8A (Narrow NIR), B11 (SWIR 1), B12 (SWIR 2)
SENTINEL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

# Model Hyperparameters
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1
}

LGBM_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 8,
    "num_leaves": 31,
    "random_state": 42,
    "n_jobs": -1
}

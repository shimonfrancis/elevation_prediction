import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Ensure HDF5 file locking is disabled on Windows (uses .env setting, defaults to "FALSE")
os.environ["HDF5_USE_FILE_LOCKING"] = os.getenv("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import h5py
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
import xarray as xr

from config import PILOT_BBOX, GEDI_DIR, SENTINEL_DIR, MODEL_DIR, OUTPUT_DIR, TARGET_CRS,LOG_DIR
from data_acquisition import get_sentinel2_composite
from alignment import extract_gedi_shots, compute_spectral_features, align_gedi_and_sentinel
from train import train_and_evaluate
from inference import run_annual_inference
from logger_config import setup_logging, get_logger

# Initialize structured logger for tests
logger = get_logger("workflow_test")

def generate_synthetic_gedi_data(bbox=PILOT_BBOX, dest_dir=GEDI_DIR, num_shots=350):
    """
    Generates a highly realistic, synthetic NASA GEDI L2A HDF5 file 
    containing orbit shots that fall perfectly within our pilot bounding box.
    Heights are spatial-correlated so the ML models have a real signal to learn!
    """
    os.makedirs(dest_dir, exist_ok=True)
    file_path = Path(dest_dir) / "synthetic_GEDI_L2A_2020.h5"
    
    logger.info("Generating synthetic GEDI waveform points for offline testing...")
    
    # 1. Randomly distribute coordinates within our AOI
    lons = np.random.uniform(bbox[0], bbox[2], num_shots)
    lats = np.random.uniform(bbox[1], bbox[3], num_shots)
    shot_numbers = np.arange(8743000001, 8743000001 + num_shots, dtype=np.uint64)
    
    # 2. Correlate height with coordinate space (e.g. taller forest in the east)
    # Plus noise to represent physical variations
    lon_normalized = (lons - bbox[0]) / (bbox[2] - bbox[0])
    lat_normalized = (lats - bbox[1]) / (bbox[3] - bbox[1])
    
    # Base height + spatial trend + random noise
    rh95_val = 5.0 + 35.0 * lon_normalized + 10.0 * np.sin(lat_normalized * np.pi) + np.random.normal(0, 3.0, num_shots)
    rh95_val = np.clip(rh95_val, 0.0, 52.0) # Clip to realistic forest values (0-52m)
    
    # 3. Create the nested HDF5 datasets matching NASA's exact layout
    # GEDI rh is a 2D matrix shape (N, 101). Index 95 is rh95 canopy top height.
    rh = np.zeros((num_shots, 101), dtype=np.float32)
    rh[:, 95] = rh95_val
    
    q_flag = np.ones(num_shots, dtype=np.int8)       # 1 = valid
    d_flag = np.zeros(num_shots, dtype=np.int8)      # 0 = no degradation
    sensitivity = np.random.uniform(0.92, 0.98, num_shots)  # > 0.9 sensitivity
    
    with h5py.File(file_path, "w") as f:
        # Loop through a power beam and a coverage beam to simulate orbits
        for beam_name in ["BEAM0000", "BEAM0101"]:
            beam_group = f.create_group(beam_name)
            
            # Write datasets
            beam_group.create_dataset("lat_lowestmode", data=lats)
            beam_group.create_dataset("lon_lowestmode", data=lons)
            beam_group.create_dataset("shot_number", data=shot_numbers)
            beam_group.create_dataset("quality_flag", data=q_flag)
            beam_group.create_dataset("degrade_flag", data=d_flag)
            beam_group.create_dataset("sensitivity", data=sensitivity)
            beam_group.create_dataset("rh", data=rh)
            
    logger.info(f"Synthetic NASA GEDI HDF5 file successfully written: {file_path.name}")
    return file_path


def validate_output_raster(raster_path, expected_crs=TARGET_CRS):
    """
    Performs automated metadata and data-quality checks on the final exported canopy height GeoTIFF.
    """
    logger.info(f"Running Automated Quality Validation on Output: {raster_path.name}...")
    
    with rasterio.open(raster_path) as src:
        # Check 1: Projection check (Should be UTM EPSG:32610 for our Oregon pilot)
        crs = str(src.crs)
        logger.info(f"  Raster CRS         : {crs}")
        if "32610" not in crs:
            logger.error(f"  [FAIL] Raster projection is not in expected UTM Zone 10N ({expected_crs}).")
            return False
        
        # Check 2: Resolution check (Should be exactly 10m x 10m pixels)
        res_x, res_y = src.res
        logger.info(f"  Raster Resolution  : {res_x:.1f}m x {res_y:.1f}m")
        if not (9.9 <= res_x <= 10.1) or not (9.9 <= res_y <= 10.1):
            logger.error(f"  [FAIL] Raster resolution is {res_x}x{res_y}m, expected 10m.")
            return False
            
        # Check 3: Grid Dimensions
        width = src.width
        height = src.height
        logger.info(f"  Raster Dimensions  : {width} x {height} pixels")
        if width < 100 or height < 100:
            logger.error("  [FAIL] Raster size is too small. Check bounding box clipping.")
            return False
            
        # Check 4: Data range and numerical sanity
        data = src.read(1)
        # Filter out NaNs
        valid_data = data[~np.isnan(data)]
        
        if len(valid_data) == 0:
            logger.error("  [FAIL] Raster contains only cloud-masked NaN values.")
            return False
            
        min_h = float(np.min(valid_data))
        max_h = float(np.max(valid_data))
        mean_h = float(np.mean(valid_data))
        
        logger.info(f"  Sanity Height Range: {min_h:.2f}m to {max_h:.2f}m")
        logger.info(f"  Mean Canopy Height : {mean_h:.2f}m")
        
        if min_h < 0.0 or max_h > 70.0:
            logger.error(f"  [FAIL] Unreasonable vegetation heights detected ({min_h}m to {max_h}m).")
            return False
            
    logger.info(f"  [PASS] All metadata and quality checks passed for {raster_path.name}!")
    return True


def run_full_workflow_test():
    """
    Executes the entire end-to-end canopy height pipeline on the Pilot area
    using synthetic GEDI data and real Sentinel-2 composite data.
    """
    # Initialize global logging structure (with warning filters applied)
    # Output tests to data/outputs/test_pipeline.log as well as stdout
    setup_logging(log_file=Path(LOG_DIR) / "test_pipeline.log")

    logger.info("=====================================================================")
    logger.info("            CANOPY HEIGHT MAPPING PIPELINE INTEGRATION TEST          ")
    logger.info("=====================================================================\n")
    
    # 1. Clean previous runs
    for f in Path(GEDI_DIR).glob("*.h5"):
        try:
            f.unlink()
        except PermissionError:
            logger.warning(f"Could not delete {f.name} (file in use). Overwriting instead.")
        
    # 2. Generate Synthetic GEDI file (to make testing work out-of-the-box)
    generate_synthetic_gedi_data()
    
    # 3. Stream and Composite real Sentinel-2 composite for 2020 (Training Year)
    try:
        s2_comp_2020 = get_sentinel2_composite(year=2020, bbox=PILOT_BBOX, dest_dir=SENTINEL_DIR)
        logger.info(f"Step 2 (Sentinel-2 Composite) passed. Output: {s2_comp_2020.name}")
    except Exception as e:
        logger.error(f"Step 2 FAILED: {e}")
        return False

    # 4. Parse synthetic GEDI shots
    df_shots = extract_gedi_shots(gedi_dir=GEDI_DIR, bbox=PILOT_BBOX)
    if df_shots.empty or len(df_shots) == 0:
        logger.error("Step 3 (GEDI Parsing) FAILED: Extracted 0 valid shots.")
        return False
    logger.info(f"Step 3 (GEDI Parsing) passed. Extracted {len(df_shots)} valid shots.")

    # 5. Sentinel-2 Feature Extraction
    features_ds = compute_spectral_features(s2_comp_2020)
    logger.info("Step 4 (Feature Engineering) passed.")

    # 6. GEDI-Sentinel Spatial Alignment
    df_dataset = align_gedi_and_sentinel(df_shots, features_ds)
    if df_dataset.empty or len(df_dataset) == 0:
        logger.error("Step 5 (Spatial Alignment) FAILED: Aligned dataset is empty.")
        return False
    logger.info("Step 5 (Spatial Alignment) passed.")

    # 7. Model Training (RF and LightGBM)
    model, features_list, metrics = train_and_evaluate(df_dataset)
    logger.info(f"Step 6 (Model Training) passed. Trained {metrics['best_model']} model.")
    logger.info(f"  R2: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.3f}m, MAE: {metrics['mae']:.3f}m")

    # 8. Annual Inference & Raster Export for 2020
    logger.info("Running Yearly Prediction / Inference for Year 2020...")
    out_raster_2020 = run_annual_inference(
        year=2020,
        model_dir=MODEL_DIR,
        sentinel_dir=SENTINEL_DIR,
        output_dir=OUTPUT_DIR
    )
    
    # 9. Verify and Validate the output georeferenced GeoTIFF
    success = validate_output_raster(out_raster_2020)
    
    if success:
        logger.info("\n=====================================================================")
        logger.info("          INTEGRATION TEST COMPLETED SUCCESSFULLY! (100% PASS)       ")
        logger.info("=====================================================================")
        logger.info("All code modules are fully operational.")
        logger.info("You can run the full pipeline with command line flags via main.py:")
        logger.info("  python main.py --years 2020 2021 2022")
        logger.info("=====================================================================")
        return True
    else:
        logger.error("\n=====================================================================")
        logger.error("              INTEGRATION TEST FAILED DURING VALIDATION             ")
        logger.error("=====================================================================")
        return False

if __name__ == "__main__":
    run_full_workflow_test()

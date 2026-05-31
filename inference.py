import os
from pathlib import Path
import joblib
import numpy as np
import xarray as xr
import rioxarray
from alignment import compute_spectral_features
from config import MODEL_DIR, OUTPUT_DIR, SENTINEL_DIR
from logger_config import get_logger

# Initialize structured logger
logger = get_logger("model_inference")

def run_annual_inference(year, model_dir=MODEL_DIR, sentinel_dir=SENTINEL_DIR, output_dir=OUTPUT_DIR):
    """
    Loads the trained model, engineers features for the target year's Sentinel-2 composite,
    runs spatial canopy height predictions, and saves the result as a georeferenced GeoTIFF.
    """
    composite_path = Path(sentinel_dir) / f"sentinel2_composite_{year}.tif"
    if not composite_path.exists():
        raise FileNotFoundError(f"Sentinel-2 composite for {year} not found at {composite_path}. "
                                "Please download/generate the composite first.")

    model_path = Path(model_dir) / "best_model.joblib"
    feature_cols_path = Path(model_dir) / "feature_columns.joblib"
    
    if not model_path.exists() or not feature_cols_path.exists():
        raise FileNotFoundError("Trained model files not found. Please run the model training script first.")

    logger.info(f"Running Canopy Height Inference for Year {year}...")
    
    # 1. Load trained model and features list
    logger.info("Loading model and feature columns...")
    model = joblib.load(model_path)
    feature_cols = joblib.load(feature_cols_path)
    
    # 2. Extract spectral and spatial neighborhood features on composite
    features_ds = compute_spectral_features(composite_path)
    
    # Store dimensions
    height = features_ds.rio.height
    width = features_ds.rio.width
    crs = features_ds.rio.crs
    transform = features_ds.rio.transform()
    
    logger.info(f"Raster dimensions: Width={width}, Height={height}")
    
    # 3. Stack and flatten features in the exact training column order
    logger.info("Stacking features for prediction...")
    stacked_features = []
    for feat in feature_cols:
        if feat not in features_ds:
            raise KeyError(f"Required feature '{feat}' not found in engineered raster features dataset.")
        stacked_features.append(features_ds[feat].values)
    
    stacked_arr = np.stack(stacked_features, axis=0) # shape (Features, Height, Width)
    
    # Reshape features to a 2D matrix of shape (Pixels, Features) for model ingestion
    # flat_features shape will be (Height * Width, Features)
    flat_features = stacked_arr.reshape(len(feature_cols), -1).T
    
    # Create mask to identify cloud-masked/NoData pixels
    # We use Band B02 (Blue) to identify NaN values
    b02_arr = features_ds["B02"].values
    nan_mask = np.isnan(b02_arr)
    flat_nan_mask = nan_mask.reshape(-1)
    
    # Initialize output array
    flat_predictions = np.zeros(flat_features.shape[0], dtype=np.float32)
    
    # Identify non-NaN pixels to predict
    valid_indices = np.where(~flat_nan_mask)[0]
    logger.info(f"Predicting canopy height for {len(valid_indices)} valid pixels...")
    
    if len(valid_indices) > 0:
        # Run model inference only on valid land pixels
        valid_features = flat_features[valid_indices]
        valid_preds = model.predict(valid_features)
        
        # Clip predicted heights to plausible ranges (minimum 0m, no negative heights)
        valid_preds = np.clip(valid_preds, 0.0, 70.0)
        flat_predictions[valid_indices] = valid_preds
        
    # Replace invalid/water pixels with NaN
    flat_predictions[flat_nan_mask] = np.nan
    
    # 4. Reshape flat predictions back to the 2D grid dimensions
    pred_raster = flat_predictions.reshape(height, width)
    
    # 5. Convert to an xarray DataArray with full coordinate metadata
    chm_da = xr.DataArray(
        pred_raster,
        coords=features_ds["B02"].coords,
        dims=features_ds["B02"].dims
    )
    chm_da.rio.write_crs(crs, inplace=True)
    
    # 6. Save CHM as GeoTIFF output
    os.makedirs(output_dir, exist_ok=True)
    output_path = Path(output_dir) / f"vegetation_height_{year}.tif"
    logger.info(f"Saving final georeferenced GeoTIFF to: {output_path}")
    chm_da.rio.to_raster(output_path)
    
    logger.info(f"Year {year} inference completed successfully!")
    return output_path

if __name__ == "__main__":
    import logger_config
    logger_config.setup_logging()
    logger.info("Testing inference module...")

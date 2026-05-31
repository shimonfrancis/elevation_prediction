import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import h5py
import rasterio
from shapely.geometry import Point
from scipy.ndimage import uniform_filter
import rioxarray
import xarray as xr
from config import GEDI_DIR, SENTINEL_BANDS, TARGET_CRS, PILOT_BBOX
from logger_config import get_logger

# Initialize structured logger
logger = get_logger("alignment")

def extract_gedi_shots(gedi_dir=GEDI_DIR, bbox=PILOT_BBOX):
    """
    Locates all downloaded GEDI L2A HDF5 files, parses them, 
    applies quality filters, and extracts valid shot data (lat, lon, rh95).
    """
    gedi_files = list(Path(gedi_dir).glob("*.h5"))
    if not gedi_files:
        logger.warning("No GEDI HDF5 files found to parse.")
        return pd.DataFrame()

    logger.info(f"Parsing {len(gedi_files)} GEDI HDF5 files...")
    all_shots = []

    for file_path in gedi_files:
        logger.info(f"Reading file: {file_path.name}")
        try:
            with h5py.File(file_path, "r") as f:
                # GEDI HDF5 files contain 8 orbital beams (4 power beams, 4 coverage beams)
                for beam_name in f.keys():
                    if not beam_name.startswith("BEAM"):
                        continue
                    
                    beam = f[beam_name]
                    # Check that necessary datasets exist in this beam
                    if "lat_lowestmode" not in beam or "lon_lowestmode" not in beam:
                        continue

                    # Load datasets from HDF5
                    lats = beam["lat_lowestmode"][:]
                    lons = beam["lon_lowestmode"][:]
                    shot_numbers = beam["shot_number"][:]
                    q_flag = beam["quality_flag"][:]
                    d_flag = beam["degrade_flag"][:]
                    sensitivity = beam["sensitivity"][:]
                    
                    # relative height waveform metrics (rh is dimensioned N x 101)
                    # rh[:, 95] is the relative height at 95% energy return (proxy for canopy top height)
                    rh = beam["rh"][:] 
                    rh95 = rh[:, 95] # In GEDI L2A version 2, rh values are in METERS

                    # Apply strict quality filters recommended by NASA:
                    # 1. Inside spatial bounding box
                    # 2. quality_flag == 1 (Valid waveform detection, no cloud interference)
                    # 3. degrade_flag == 0 (No orbital positioning/pointing degradation)
                    # 4. sensitivity > 0.9 (Strong signal-to-noise ratio in canopy areas)
                    # 5. Canopy height is physically plausible (0m to 70m)
                    mask = (
                        (lons >= bbox[0]) & (lons <= bbox[2]) &
                        (lats >= bbox[1]) & (lats <= bbox[3]) &
                        (q_flag == 1) &
                        (d_flag == 0) &
                        (sensitivity > 0.9) &
                        (rh95 >= 0.0) & (rh95 <= 70.0)
                    )

                    valid_idx = np.where(mask)[0]
                    for idx in valid_idx:
                        all_shots.append({
                            "shot_number": int(shot_numbers[idx]),
                            "longitude": float(lons[idx]),
                            "latitude": float(lats[idx]),
                            "canopy_height": float(rh95[idx])
                        })
        except Exception as e:
            logger.error(f"Error reading GEDI file {file_path.name}: {e}")
            continue

    df_shots = pd.DataFrame(all_shots)
    logger.info(f"Extracted {len(df_shots)} valid quality-filtered GEDI shots.")
    return df_shots


def compute_spectral_features(raster_path):
    """
    Opens the Sentinel-2 composite, calculates spectral indices (NDVI, NDRE, EVI),
    and computes local 3x3 sliding-window neighborhood statistics (mean, std dev) 
    to provide the machine learning model with vital spatial context.
    """
    logger.info(f"Feature Engineering on Sentinel-2 Composite: {raster_path.name}...")
    
    # Load composite with rioxarray
    ds = rioxarray.open_rasterio(raster_path)
    
    # Extract bands
    bands_dict = {}
    for i, band_name in enumerate(SENTINEL_BANDS):
        # xarray raster bands are 1-indexed, we assign them their proper band name
        # We drop the 'band' coordinate to prevent index calculation alignment conflicts
        bands_dict[band_name] = ds.sel(band=i+1).drop_vars("band").astype(np.float32)

        
    # Scale spectral values from digital numbers (0-10000) to reflectance (0.0-1.0)
    # Sentinel-2 standard scaling factor is 10000.
    for b in bands_dict:
        bands_dict[b] = bands_dict[b] / 10000.0

    # Calculate standard spectral indices
    # 1. NDVI (Normalized Difference Vegetation Index) - basic vegetation density
    nir = bands_dict["B08"]
    red = bands_dict["B04"]
    ndvi = (nir - red) / (nir + red + 1e-8)
    ndvi = ndvi.clip(-1.0, 1.0)
    
    # 2. NDRE (Normalized Difference Red Edge) - sensitive to tall/dense canopy chlorophyll
    nir_narrow = bands_dict["B8A"]
    red_edge1 = bands_dict["B05"]
    ndre = (nir_narrow - red_edge1) / (nir_narrow + red_edge1 + 1e-8)
    ndre = ndre.clip(-1.0, 1.0)
    
    # 3. EVI (Enhanced Vegetation Index) - structural canopy signal
    blue = bands_dict["B02"]
    evi = 2.5 * ((nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0 + 1e-8))
    evi = evi.clip(-2.0, 2.0)

    # Compile engineered bands
    features = {
        **bands_dict,
        "NDVI": ndvi,
        "NDRE": ndre,
        "EVI": evi
    }

    # Calculate local 3x3 neighborhood statistics for NDVI and EVI using uniform filters
    # Neighborhood Mean & SD act as structural proxies (textures) resembling deep learning kernels
    for idx_name, idx_raster in [("NDVI", ndvi), ("EVI", evi)]:
        idx_arr = idx_raster.values
        
        # Scipy fast sliding window filter
        mean_arr = uniform_filter(idx_arr, size=3)
        mean_sq_arr = uniform_filter(idx_arr**2, size=3)
        var_arr = np.clip(mean_sq_arr - mean_arr**2, 0, None)
        std_arr = np.sqrt(var_arr)
        
        # Save back as xarray DataArrays matching coordinates
        features[f"{idx_name}_mean3"] = xr.DataArray(mean_arr, coords=idx_raster.coords, dims=idx_raster.dims)
        features[f"{idx_name}_std3"] = xr.DataArray(std_arr, coords=idx_raster.coords, dims=idx_raster.dims)

    # Convert features dictionary into a single xarray Dataset
    features_ds = xr.Dataset(features)
    # Ensure correct spatial metadata/projection is retained
    features_ds = features_ds.rio.write_crs(ds.rio.crs)
    
    return features_ds


def align_gedi_and_sentinel(df_shots, features_ds):
    """
    Spatially aligns GEDI point shots with the Sentinel-2 feature raster grid,
    reprojects vector coordinates, samples pixels, and outputs a clean tabular DataFrame.
    """
    if df_shots.empty:
        logger.warning("Empty GEDI shots DataFrame. Cannot perform spatial alignment.")
        return pd.DataFrame()
        
    logger.info("Spatially aligning GEDI shots with Sentinel-2 raster grid...")
    
    # 1. Convert GEDI shots DataFrame to GeoDataFrame in WGS84 coordinates (EPSG:4326)
    gdf_gedi = gpd.GeoDataFrame(
        df_shots,
        geometry=gpd.points_from_xy(df_shots["longitude"], df_shots["latitude"]),
        crs="EPSG:4326"
    )
    
    # 2. Reproject GeoDataFrame coordinates to match the raster grid's CRS (UTM UTM UTM!)
    raster_crs = features_ds.rio.crs
    logger.info(f"Reprojecting GEDI points from EPSG:4326 to raster CRS: {raster_crs}")
    gdf_gedi_projected = gdf_gedi.to_crs(raster_crs)
    
    # 3. Extract feature band names
    feature_names = list(features_ds.data_vars)
    
    # 4. Sample raster at each GEDI coordinate using rasterio sample functionality
    coords = [(geom.x, geom.y) for geom in gdf_gedi_projected.geometry]
    
    # Store sampled values in a dictionary
    sampled_data = {feat: [] for feat in feature_names}
    
    # Write feature dataset temporary to memory for multi-band sampling or sample variables directly
    # To sample efficiently, we convert features Dataset to a multi-band numpy array
    stacked_arr = features_ds.to_array().values # shape (Bands, Height, Width)
    transform = features_ds.rio.transform()
    
    # Loop over coordinates and perform raster index lookups
    logger.info("Sampling pixel and texture values at each shot coordinate...")
    valid_samples = []
    
    for shot_idx, (x, y) in enumerate(coords):
        # Convert UTM coordinates (x,y) to row, col indices of the raster
        row, col = rasterio.transform.rowcol(transform, x, y)
        
        # Check if indices fall inside the raster bounds
        if 0 <= row < stacked_arr.shape[1] and 0 <= col < stacked_arr.shape[2]:
            pixel_vals = stacked_arr[:, row, col]
            # Ensure none of the extracted features are NaNs (e.g. from cloud-masked pixels)
            if not np.isnan(pixel_vals).any():
                sample_dict = {
                    "shot_number": gdf_gedi_projected.iloc[shot_idx]["shot_number"],
                    "longitude": gdf_gedi_projected.iloc[shot_idx]["longitude"],
                    "latitude": gdf_gedi_projected.iloc[shot_idx]["latitude"],
                    "canopy_height": gdf_gedi_projected.iloc[shot_idx]["canopy_height"],
                    "utm_x": x,
                    "utm_y": y
                }
                # Add all spectral bands, indices, and textures to sample
                for feat_idx, feat in enumerate(feature_names):
                    sample_dict[feat] = float(pixel_vals[feat_idx])
                valid_samples.append(sample_dict)

    df_dataset = pd.DataFrame(valid_samples)
    logger.info(f"Alignment complete! Generated training dataset with {len(df_dataset)} rows and {len(df_dataset.columns)} columns.")
    return df_dataset

if __name__ == "__main__":
    import logger_config
    logger_config.setup_logging()
    logger.info("Testing alignment pipeline module...")

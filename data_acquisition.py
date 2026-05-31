import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from rasterio.warp import transform_bounds
import rioxarray
from shapely.geometry import box
import pystac_client
import planetary_computer
import earthaccess
from config import GEDI_DIR, SENTINEL_DIR, SENTINEL_BANDS, PILOT_BBOX
from logger_config import get_logger

# Initialize structured logger
logger = get_logger("data_acquisition")

def download_gedi_data(bbox=PILOT_BBOX, start_date="2020-06-01", end_date="2020-09-30", dest_dir=GEDI_DIR):
    """
    Search and download GEDI L2A HDF5 files using NASA earthaccess library.
    Requires NASA Earthdata credentials (can be set as EARTHDATA_USERNAME and EARTHDATA_PASSWORD env variables).
    """
    logger.info("Searching NASA Earthdata for GEDI L2A (GEDI02_A)...")
    
    try:
        # Check credentials and login
        auth = earthaccess.login(strategy="environment")
        logger.info("Logged into NASA Earthdata successfully!")
    except Exception as e:
        logger.warning(f"Earthdata login unsuccessful: {e}")
        logger.warning("Continuing... (If GEDI files are already present in your directory, they will be used).")
        return list(Path(dest_dir).glob("*.h5"))

    try:
        # Search for GEDI02_A (L2A version 2)
        results = earthaccess.search_data(
            short_name="GEDI02_A",
            version="002",
            bounding_box=tuple(bbox),
            temporal=(start_date, end_date)
        )
        
        logger.info(f"Found {len(results)} GEDI L2A granules for the query.")
        if len(results) == 0:
            logger.info("No new GEDI granules found.")
            return list(Path(dest_dir).glob("*.h5"))
        
        # Download files
        downloaded = earthaccess.download(results, str(dest_dir))
        logger.info(f"Successfully downloaded {len(downloaded)} GEDI files.")
        return [Path(p) for p in downloaded]
    
    except Exception as e:
        logger.error(f"Error during GEDI search/download: {e}")
        return list(Path(dest_dir).glob("*.h5"))


def get_sentinel2_composite(year, bbox=PILOT_BBOX, dest_dir=SENTINEL_DIR):
    """
    Query Microsoft Planetary Computer for summer Sentinel-2 scenes,
    selects the single cleanest scene (lowest cloud cover), applies Scene
    Classification Layer (SCL) cloud masks, and saves it as a multi-band GeoTIFF.
    """
    dest_path = Path(dest_dir) / f"sentinel2_composite_{year}.tif"
    if dest_path.exists():
        logger.info(f"Sentinel-2 composite for {year} already exists at {dest_path}")
        return dest_path
    
    logger.info(f"Fetching Sentinel-2 data for {year}...")
    
    # Establish connection with Microsoft Planetary Computer
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1"
    catalog = pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)
    
    # Summer search window (Northern Hemisphere summer is peak greenness)
    start_date = f"{year}-06-15"
    end_date = f"{year}-09-15"
    
    # Search for Sentinel-2 Level-2A imagery
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": 20}}  # Filter scenes with less than 20% cloud cover
    )
    
    items = search.item_collection()
    logger.info(f"Found {len(items)} Sentinel-2 scenes for {year} in STAC search.")
    if len(items) == 0:
        raise ValueError(f"No Sentinel-2 scenes found for year {year} in date range {start_date} to {end_date}.")
    
    # Sort items by cloud cover percentage (ascending) to select the single cleanest scene
    sorted_items = sorted(items, key=lambda x: x.properties.get("eo:cloud_cover", 100))
    best_item = sorted_items[0]
    best_date = best_item.properties.get("datetime", "")[:10]
    best_cloud = best_item.properties.get("eo:cloud_cover", 100)
    
    logger.info(f"Selected the single cleanest scene for processing:")
    logger.info(f"  - Date       : {best_date}")
    logger.info(f"  - Scene ID   : {best_item.id}")
    logger.info(f"  - Cloud Cover: {best_cloud:.2f}%")
    
    # Create the bounding box geometry
    geom_box = box(*bbox)
    
    # Process only the single best scene
    item = best_item
    item_id = item.id
    
    logger.info("Streaming and cropping cloud-masked bands for the single scene...")
    try:
        # Initialize bands dictionary for this scene
        bands_dict = {}
        
        # 1. Read visible B02 (10m) first to set the baseline grid template dimensions
        b02_asset = item.assets["B02"]
        with rioxarray.open_rasterio(b02_asset.href) as b02_raw:
            b02 = b02_raw.rio.clip([geom_box], crs="EPSG:4326")
            b02 = b02.squeeze().load()
            bands_dict["B02"] = b02
        
        # 2. Load SCL (Scene Classification Layer) to perform cloud masking
        scl_asset = item.assets["SCL"]
        with rioxarray.open_rasterio(scl_asset.href) as scl_raw:
            scl = scl_raw.rio.clip([geom_box], crs="EPSG:4326")
            scl = scl.squeeze().load()
            
        # Reproject the SCL integer band to match B02 template (avoids reprojecting boolean arrays)
        scl_resampled = scl.rio.reproject_match(
            b02, resampling=rasterio.enums.Resampling.nearest
        )
        
        # Define clear pixels on the 10m grid: 4 (Vegetation), 5 (Bare Soil), 6 (Water)
        clear_mask_resampled = scl_resampled.isin([4, 5, 6])
        
        # Load other bands
        for band in SENTINEL_BANDS:
            if band == "B02":
                continue
            asset = item.assets[band]
            with rioxarray.open_rasterio(asset.href) as band_raw:
                band_clipped = band_raw.rio.clip([geom_box], crs="EPSG:4326")
                band_data = band_clipped.squeeze().load()
                
                # If 20m band, resample to 10m (match B02 grid)
                if band_data.shape != b02.shape:
                    band_data = band_data.rio.reproject_match(
                        b02, resampling=rasterio.enums.Resampling.bilinear
                    )
                
                # Apply SCL cloud mask (replace cloudy/shadowed pixels with NaN)
                band_data = band_data.astype(np.float32).where(clear_mask_resampled)
                bands_dict[band] = band_data
        
        # Also apply cloud mask to B02
        bands_dict["B02"] = bands_dict["B02"].astype(np.float32).where(clear_mask_resampled)
        
        # Convert list of bands into a DataArray with band dimension
        bands_list = [bands_dict[band] for band in SENTINEL_BANDS]
        composite_arr = xr.concat(bands_list, dim="band")
        composite_arr = composite_arr.assign_coords(band=SENTINEL_BANDS)
        
        # Save as Geotiff
        logger.info(f"Saving single-scene composite to {dest_path}")
        composite_arr.rio.to_raster(dest_path)
        
        logger.info("[SUCCESS] Single-scene Sentinel-2 composite saved successfully.")
        return dest_path
        
    except Exception as e:
        logger.error(f"Failed to process the best Sentinel-2 scene {item_id}: {e}")
        raise e

if __name__ == "__main__":
    # Test downloading and compositing
    import logger_config
    logger_config.setup_logging()
    
    os.makedirs(GEDI_DIR, exist_ok=True)
    os.makedirs(SENTINEL_DIR, exist_ok=True)
    
    logger.info("Testing data acquisition setup...")
    try:
        comp_file = get_sentinel2_composite(2020)
        logger.info(f"Composite completed successfully: {comp_file}")
    except Exception as e:
        logger.error(f"Sentinel-2 test failed: {e}")

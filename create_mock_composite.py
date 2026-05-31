import os
import numpy as np
import xarray as xr
import rioxarray
from rasterio.warp import transform_bounds
from config import PILOT_BBOX, SENTINEL_BANDS, SENTINEL_DIR
from logger_config import setup_logging, get_logger

# Initialize logging
setup_logging()
logger = get_logger("mock_composite")

def main():
    logger.info("Initializing mock Sentinel-2 composite generator...")
    dest_path = os.path.join(SENTINEL_DIR, "sentinel2_composite_2020.tif")
    
    # 1. Project pilot bounding box (EPSG:4326) to UTM Zone 10N (EPSG:32610)
    logger.info(f"Projecting AOI bounding box to UTM projection (EPSG:32610)...")
    xmin, ymin, xmax, ymax = transform_bounds(
        "EPSG:4326", "EPSG:32610", 
        PILOT_BBOX[0], PILOT_BBOX[1], PILOT_BBOX[2], PILOT_BBOX[3]
    )
    
    # 2. Establish 10m grid spacing coordinates
    res = 10.0
    x_coords = np.arange(xmin, xmax, res, dtype=np.float64)
    y_coords = np.arange(ymax, ymin, -res, dtype=np.float64)  # Top-down in raster space
    
    width = len(x_coords)
    height = len(y_coords)
    logger.info(f"Grid Dimensions computed: Width={width} pixels, Height={height} pixels")
    
    # 3. Generate synthetic reflectance bands dimensioned (Bands, Height, Width)
    # Digital Numbers scale from 0 to 10000 (standard Sentinel-2 L2A product scaling).
    # We correlate reflectance with longitude (West-East) to match the forest canopy height signal:
    # - Eastern region: Dense, tall forest (higher NIR reflection, higher red absorption).
    # - Western region: Shrubland / shorter forest (lower NIR, higher red reflectance).
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    x_norm = (x_grid - xmin) / (xmax - xmin)  # 0.0 (West) to 1.0 (East)
    y_norm = (y_grid - ymin) / (ymax - ymin)  # 0.0 (South) to 1.0 (North)
    
    # Add random noise to make the textures interesting for the 3x3 local filters
    noise = np.random.normal(0, 0.05, (height, width))
    
    # Create reflectance bands (Digital Numbers scaling: 0 - 10000)
    bands_data = {}
    
    # Visible Blue (absorbed by vegetation): ~500 in East, ~800 in West
    bands_data["B02"] = (800 - 300 * x_norm + 100 * noise).clip(100, 10000).astype(np.float32)
    # Visible Green: ~700 in East, ~1100 in West
    bands_data["B03"] = (1100 - 400 * x_norm + 120 * noise).clip(100, 10000).astype(np.float32)
    # Visible Red (strongly absorbed by active chlorophyll): ~400 in East, ~900 in West
    bands_data["B04"] = (900 - 500 * x_norm + 80 * noise).clip(100, 10000).astype(np.float32)
    
    # Red-Edge Bands (vegetation boundary)
    bands_data["B05"] = (1500 + 400 * x_norm + 150 * noise).clip(100, 10000).astype(np.float32)
    bands_data["B06"] = (2600 + 900 * x_norm + 200 * noise).clip(100, 10000).astype(np.float32)
    bands_data["B07"] = (3100 + 1100 * x_norm + 250 * noise).clip(100, 10000).astype(np.float32)
    
    # Near-Infrared (NIR - strongly reflected by structured leaves): ~2800 in West, ~4500 in East
    bands_data["B08"] = (2800 + 1700 * x_norm + 300 * noise).clip(100, 10000).astype(np.float32)
    bands_data["B8A"] = (3000 + 1600 * x_norm + 280 * noise).clip(100, 10000).astype(np.float32)
    
    # Shortwave Infrared (SWIR - water content proxies): ~2200 in West, ~1500 in East
    bands_data["B11"] = (2200 - 700 * x_norm + 200 * noise).clip(100, 10000).astype(np.float32)
    bands_data["B12"] = (1600 - 600 * x_norm + 150 * noise).clip(100, 10000).astype(np.float32)
    
    # Combine bands into a list in the exact SENTINEL_BANDS order
    bands_list = [xr.DataArray(bands_data[b], coords=[y_coords, x_coords], dims=["y", "x"]) for b in SENTINEL_BANDS]
    
    # Concatenate along the band dimension
    composite_arr = xr.concat(bands_list, dim="band")
    composite_arr = composite_arr.assign_coords(band=SENTINEL_BANDS)
    
    # Assign CRS projection coordinate metadata
    composite_arr.rio.write_crs("EPSG:32610", inplace=True)
    
    # Export to GeoTIFF
    logger.info(f"Writing mock 10-band GeoTIFF composite to: {dest_path}")
    composite_arr.rio.to_raster(dest_path)
    logger.info("[SUCCESS] Mock Sentinel-2 composite created locally and written to disk!")
    logger.info("The pipeline will now skip online downloads and run fully offline for 2020.")

if __name__ == "__main__":
    main()

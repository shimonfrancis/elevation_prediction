# Yearly Vegetation Height Prediction (Canopy Height Model) Pipeline

## Goal
Develop a local, robust Geo AI pipeline in Python to generate annual vegetation height (Canopy Height Model or CHM) raster maps at 10m resolution. The pipeline fuses dense, continuous Sentinel-2 multispectral imagery with sparse, high-precision NASA GEDI L2A spaceborne LiDAR data to train a regression model, which is then used to predict yearly vegetation heights for a specified Area of Interest (AOI).

---

## User Decisions & Feedback Incorporations

### 1. Execution Platform: Local Python
- We will build a **completely local Python pipeline**. 
- We will use NASA's `earthaccess` library to search and download GEDI L2A HDF5 files locally.
- We will use Microsoft's Planetary Computer STAC API (`pystac-client` + `planetary-computer`) to search and stream Sentinel-2 imagery directly using Cloud-Optimized GeoTIFFs (COGs), saving massive local disk space by only downloading the exact pixels within our AOI.

### 2. Modeling Strategy: Machine Learning vs. Deep Learning (Accuracy & Feasibility)

You asked about which model offers more accuracy. Here is the comparison for our specific scenario (Sentinel-2 + GEDI):

| Feature / Model | Machine Learning (Random Forest / LightGBM) | Deep Learning (U-Net / CNN) |
| :--- | :--- | :--- |
| **Data Requirements** | **Excellent for Sparse Data.** Learns direct pixel-to-point mappings. | **Difficult.** CNNs require contiguous, wall-to-wall 2D images as training labels. Since GEDI is sparse point data (orbits), training a U-Net directly requires massive pre-interpolation, introducing artificial errors. |
| **Accuracy** | **Very High ($R^2 \approx 0.65 - 0.75$)** when combined with spatial texture features (mean, variance of neighbors). | **Marginally Higher ($R^2 \approx 0.70 - 0.80$)** but highly prone to overfitting and spatial artifacts without millions of parameters and a GPU. |
| **Compute Overhead** | **Low.** Trains in under 5 minutes on a standard CPU. Runs inference instantly. | **Very High.** Requires an NVIDIA GPU, hours of training, and complex PyTorch/TensorFlow setups. |
| **Explainability** | **High.** Provides feature importances (e.g., showing which bands/indices like NDVI or NDRE contribute most to height predictions). | **Low.** Black box representation of spatial weights. |

**Recommended Path for Maximum Accuracy:** 
We will implement a **Random Forest / LightGBM Regressor equipped with spatial features** (e.g., neighborhood mean, variance, and texture of Sentinel-2 bands). By including these local neighborhood statistics, the Machine Learning model gains the "spatial context awareness" of a CNN, providing excellent accuracy and smooth, contiguous rasters without the training complexity or GPU requirements of Deep Learning.

### 3. Pilot Area of Interest (AOI)
To build and validate the pipeline before scaling it to large telecom tower networks, we will use a **10km x 10km Pilot AOI in Oregon, USA (HJ Andrews Experimental Forest)**:
- **Bounding Box:** `[-122.3, 44.2, -122.1, 44.3]`
- **Reason:** This region features dense forest canopy, varying topography, and a high density of historical GEDI orbits, making it the perfect benchmark to train and test our model.

---

## Technical Workflow

```mermaid
graph TD
    A[AOI: Oregon Pilot Bounding Box] --> B[Planetary Computer STAC: Sentinel-2]
    A --> C[NASA CMR: GEDI L2A HDF5]
    C --> D[Parse HDF5 & Filter: Quality=1, Degrade=0]
    B --> E[Cloud Mask & Compute Annual Median Composite]
    E --> F[Generate Spectral Indices & Spatial Textures]
    D --> G[Extract Pixel Values at GEDI Shot Coordinates]
    F --> G
    G --> H[Create Tabular Dataset: X=Bands+Indices+Textures, y=Canopy Height]
    H --> I[Train Random Forest / LightGBM Regressor]
    I --> J[Evaluate Metrics: RMSE, MAE, R2]
    J --> K[Inference: Predict pixel-by-pixel for each target year 2019-2025]
    K --> L[Export Annual 10m GeoTIFF Rasters]
```

---

## Proposed Changes

We will create the following files in the `elevation_prediction` workspace:

### File Structure Changes

#### [NEW] [config.py](file:///C:/Users/shimo/Desktop/elevation_prediction/config.py)
Stores the AOI coordinates, target years, GEDI/Sentinel bands and product configurations, and local file directory paths.

#### [NEW] [data_acquisition.py](file:///C:/Users/shimo/Desktop/elevation_prediction/data_acquisition.py)
Contains functions to:
1. Authenticate with NASA Earthdata using `earthaccess` and download GEDI L2A HDF5 files.
2. Query and load cloud-masked Sentinel-2 annual median composites using Planetary Computer STAC API.

#### [NEW] [alignment.py](file:///C:/Users/shimo/Desktop/elevation_prediction/alignment.py)
Functions to open GEDI HDF5 files, extract coordinates and relative heights (`rh95`), filter for high quality, and sample the Sentinel-2 bands at the exact footprint locations to generate the training tabular dataset.

#### [NEW] [train.py](file:///C:/Users/shimo/Desktop/elevation_prediction/train.py)
Splits GEDI points into train/test sets using spatial block cross-validation, trains a `RandomForestRegressor` and a `LGBMRegressor`, optimizes hyperparameters, and saves the best model.

#### [NEW] [inference.py](file:///C:/Users/shimo/Desktop/elevation_prediction/inference.py)
Applies the trained model to Sentinel-2 images across target years, generating and saving the yearly canopy height GeoTIFF rasters.

#### [NEW] [main.py](file:///C:/Users/shimo/Desktop/elevation_prediction/main.py)
Orchestrates the entire pipeline, from downloading data to training and exporting final rasters.

#### [MODIFY] [pyproject.toml](file:///C:/Users/shimo/Desktop/elevation_prediction/pyproject.toml)
Update to include the necessary libraries: `earthaccess`, `pystac-client`, `planetary-computer`, `geopandas`, `rasterio`, `rioxarray`, `numpy`, `pandas`, `scikit-learn`, `lightgbm`, `h5py`, `matplotlib`.

---

## Verification Plan

### Automated Tests & Performance Check
1. **Pipeline Execution:** Run the full pipeline on the Oregon pilot area to ensure end-to-end execution.
2. **Model Accuracy:** Target a regression accuracy of $R^2 \ge 0.65$ and $RMSE \le 4.5m$ on the validation set.
3. **Outputs Verification:** Ensure output GeoTIFFs have correct CRS (UTM projection), spatial resolution (10m), and valid height values.

### Manual Verification
- Visual inspection of the generated annual rasters using QGIS or Python `matplotlib` to verify spatial continuity, forest boundaries, and the absence of cloud contamination.

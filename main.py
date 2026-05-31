import os
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from config import PILOT_BBOX, TARGET_YEARS, GEDI_DIR, SENTINEL_DIR, MODEL_DIR, OUTPUT_DIR,LOG_DIR
from data_acquisition import download_gedi_data, get_sentinel2_composite
from alignment import extract_gedi_shots, compute_spectral_features, align_gedi_and_sentinel
from train import train_and_evaluate
from inference import run_annual_inference
from logger_config import setup_logging, get_logger

# Initialize structured logger for CLI main entry point
logger = get_logger("orchestrator")

def main():
    parser = argparse.ArgumentParser(
        description="GeoAI Vegetation Height (Canopy Height Model) Yearly Mapping Pipeline"
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=PILOT_BBOX,
        help="Bounding Box coordinates [min_lon, min_lat, max_lon, max_lat] (default: Oregon Pilot AOI)"
    )
    parser.add_argument(
        "--training-year",
        type=int,
        default=2020,
        help="Sentinel-2 composite year to use for training the model (default: 2020)"
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=TARGET_YEARS,
        help="List of target years to generate annual canopy height rasters for (default: 2020-2024)"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip the model training step (requires an already trained best_model.joblib)"
    )
    parser.add_argument(
        "--gedi-start",
        type=str,
        default="2020-06-01",
        help="Start date for NASA GEDI orbits search (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--gedi-end",
        type=str,
        default="2020-09-30",
        help="End date for NASA GEDI orbits search (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=str(Path(LOG_DIR) / "pipeline.log"),
        help="Path to save the execution logs (default: data/outputs/pipeline.log)"
    )

    args = parser.parse_args()

    # Set up global logging structure (with suppression of casting warnings)
    setup_logging(log_file=args.log_file)

    logger.info("=====================================================================")
    logger.info("      VEGETATION HEIGHT (CANOPY HEIGHT MODEL) YEARLY PIPELINE        ")
    logger.info("=====================================================================")
    logger.info(f"Area of Interest (BBOX) : {args.bbox}")
    logger.info(f"Training Year           : {args.training_year}")
    logger.info(f"Target Prediction Years : {args.years}")
    logger.info(f"GEDI Temporal Range     : {args.gedi_start} to {args.gedi_end}")
    logger.info(f"Pipeline Logs Location  : {args.log_file}")
    logger.info("=====================================================================\n")

    # Step 1: Model Training Pipeline
    if not args.skip_training:
        logger.info("=== STAGE 1: DATA ACQUISITION & MODEL TRAINING ===")
        
        # 1. Download NASA GEDI orbits HDF5 files
        gedi_files = download_gedi_data(
            bbox=args.bbox,
            start_date=args.gedi_start,
            end_date=args.gedi_end,
            dest_dir=GEDI_DIR
        )
        
        # 2. Download / Generate Sentinel-2 cloud-masked composite for the training year
        try:
            s2_composite_path = get_sentinel2_composite(
                year=args.training_year,
                bbox=args.bbox,
                dest_dir=SENTINEL_DIR
            )
        except Exception as e:
            logger.error(f"CRITICAL ERROR: Failed to acquire Sentinel-2 composite for training: {e}")
            logger.error("Cannot proceed with model training without S2 imagery.")
            sys.exit(1)

        # 3. Parse and extract GEDI point heights
        df_shots = extract_gedi_shots(gedi_dir=GEDI_DIR, bbox=args.bbox)
        
        if df_shots.empty:
            logger.warning("No valid GEDI shots extracted.")
            logger.warning("If you do not have NASA Earthdata Login set up, this is expected.")
            logger.warning("Please run our test script 'test_workflow.py' to generate synthetic GEDI files ")
            logger.warning("so you can test the training and inference pipeline out-of-the-box!")
            logger.warning("Stopping. To test, run: python test_workflow.py")
            sys.exit(0)

        # 4. Generate Sentinel-2 spectral and spatial features
        features_ds = compute_spectral_features(s2_composite_path)

        # 5. Align GEDI vector points with Sentinel-2 pixels
        df_dataset = align_gedi_and_sentinel(df_shots, features_ds)

        if df_dataset.empty:
            logger.error("CRITICAL ERROR: Spatial alignment generated an empty training set.")
            logger.error("Please check that your GEDI coordinates fall within the Sentinel-2 composite boundaries.")
            sys.exit(1)

        # 6. Train the machine learning models and save the best estimator
        best_model, feature_cols, metrics = train_and_evaluate(df_dataset)
        logger.info("=== STAGE 1 COMPLETED SUCCESSFULLY! ===")
        logger.info(f"Best Model trained: {metrics['best_model']}")
        logger.info(f"Validation R2 score: {metrics['r2']:.4f}")
        logger.info(f"Validation RMSE    : {metrics['rmse']:.3f} meters")
        logger.info("=====================================================================\n")
    else:
        logger.info("=== STAGE 1: SKIPPED TRAINING (Using pre-trained model files) ===\n")
        model_path = Path(MODEL_DIR) / "best_model.joblib"
        if not model_path.exists():
            logger.error(f"CRITICAL ERROR: Model file '{model_path}' not found.")
            logger.error("You must train a model first before skipping training.")
            sys.exit(1)

    # Step 2: Annual Inference Pipeline
    logger.info("=== STAGE 2: ANNUAL INFERENCE & GEO-TIFF EXPORT ===")
    
    successful_years = []
    failed_years = []
    
    for year in args.years:
        logger.info(f"--- Processing Year {year} ---")
        try:
            # 1. Fetch Sentinel-2 composite for prediction year
            # (Note: If it already exists locally, get_sentinel2_composite returns it instantly)
            s2_composite_path = get_sentinel2_composite(
                year=year,
                bbox=args.bbox,
                dest_dir=SENTINEL_DIR
            )
            
            # 2. Run model predictions and save annual GeoTIFF
            out_raster = run_annual_inference(
                year=year,
                model_dir=MODEL_DIR,
                sentinel_dir=SENTINEL_DIR,
                output_dir=OUTPUT_DIR
            )
            successful_years.append((year, out_raster))
        except Exception as e:
            logger.error(f"Failed to generate canopy height map for year {year}: {e}")
            failed_years.append(year)
            continue
            
    logger.info("=====================================================================")
    logger.info("                         PIPELINE SUMMARY                            ")
    logger.info("=====================================================================")
    logger.info(f"Successfully mapped years ({len(successful_years)}):")
    for year, raster_path in successful_years:
        logger.info(f"  - {year}: {raster_path.name}")
    
    if failed_years:
        logger.warning(f"Failed years ({len(failed_years)}): {failed_years}")
        
    logger.info(f"All generated rasters are saved in the outputs folder: {OUTPUT_DIR}")
    logger.info("=====================================================================")

if __name__ == "__main__":
    main()

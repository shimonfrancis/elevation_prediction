import os
import pandas as pd
from alignment import extract_gedi_shots
from config import GEDI_DIR, PILOT_BBOX
from logger_config import setup_logging, get_logger

# Initialize logging
setup_logging()
logger = get_logger("gedi_exporter")

def main():
    logger.info("Extracting GEDI shots from HDF5 files...")
    
    # Extract points from the GEDI orbits
    df = extract_gedi_shots(GEDI_DIR, PILOT_BBOX)
    
    if df.empty:
        logger.error("No valid GEDI shots found to export. Make sure HDF5 files are in data/gedi/.")
        return
        
    # Define output path
    csv_path = os.path.join(GEDI_DIR, "gedi_points.csv")
    
    # Save as CSV
    df.to_csv(csv_path, index=False)
    logger.info(f"Successfully exported {len(df)} GEDI point observations to: {csv_path}")
    logger.info("You can now load this CSV directly into QGIS as a point vector layer!")

if __name__ == "__main__":
    main()

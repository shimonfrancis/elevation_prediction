import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
from config import MODEL_DIR, OUTPUT_DIR, RF_PARAMS, LGBM_PARAMS
from logger_config import get_logger

# Initialize structured logger
logger = get_logger("model_training")

def train_and_evaluate(df_dataset):
    """
    Splits the aligned dataset geographically (Spatial Split),
    trains Random Forest and LightGBM regressor models, 
    tracks parameters, metrics, and models using MLflow,
    compares performance, saves the best model, and plots feature importances.
    """
    if df_dataset.empty or len(df_dataset) < 10:
        raise ValueError("Insufficient data to train a machine learning model.")

    logger.info(f"Starting Model Training on {len(df_dataset)} spatial samples")
    
    # Set the MLflow Experiment
    mlflow.set_experiment("vegetation-height-prediction")
    
    # 1. Define Features (X) and Target (y)
    meta_cols = ["shot_number", "longitude", "latitude", "utm_x", "utm_y", "canopy_height"]
    feature_cols = [c for c in df_dataset.columns if c not in meta_cols]
    
    X = df_dataset[feature_cols]
    y = df_dataset["canopy_height"]
    
    logger.info(f"Features used for training ({len(feature_cols)}): {', '.join(feature_cols)}")

    # 2. Spatial Block Split
    lon_median = df_dataset["longitude"].median()
    train_mask = df_dataset["longitude"] < lon_median
    test_mask = ~train_mask
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    logger.info(f"Spatial split threshold (Longitude): {lon_median:.5f}")
    logger.info(f"  Training samples (Western region): {len(X_train)} ({len(X_train)/len(X):.1%})")
    logger.info(f"  Testing samples (Eastern region): {len(X_test)} ({len(X_test)/len(X):.1%})")
    
    if len(X_train) < 5 or len(X_test) < 5:
        logger.warning("Spatial split resulted in too few samples. Falling back to a random split.")
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 3. Model Training & MLflow Tracking
    with mlflow.start_run() as run:
        # Log Dataset Metadata
        mlflow.log_param("num_samples", len(df_dataset))
        mlflow.log_param("num_features", len(feature_cols))
        mlflow.log_param("spatial_split_longitude", lon_median)
        mlflow.log_param("features_list", ",".join(feature_cols))

        # Model 1: Random Forest Regressor
        logger.info("Training Random Forest Regressor...")
        rf_model = RandomForestRegressor(**RF_PARAMS)
        rf_model.fit(X_train, y_train)
        
        y_pred_rf = rf_model.predict(X_test)
        rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
        mae_rf = mean_absolute_error(y_test, y_pred_rf)
        r2_rf = r2_score(y_test, y_pred_rf)
        
        logger.info("Random Forest Results on Validation Set:")
        logger.info(f"  R2 Score : {r2_rf:.4f}")
        logger.info(f"  RMSE     : {rmse_rf:.3f} meters")
        logger.info(f"  MAE      : {mae_rf:.3f} meters")

        # Log Random Forest Parameters & Metrics
        for param, val in RF_PARAMS.items():
            mlflow.log_param(f"rf_{param}", val)
        mlflow.log_metric("rf_R2", r2_rf)
        mlflow.log_metric("rf_RMSE_m", rmse_rf)
        mlflow.log_metric("rf_MAE_m", mae_rf)

        # Model 2: LightGBM Regressor
        logger.info("Training LightGBM Regressor...")
        lgbm_model = LGBMRegressor(**LGBM_PARAMS)
        lgbm_model.fit(X_train, y_train)
        
        y_pred_lgbm = lgbm_model.predict(X_test)
        rmse_lgbm = np.sqrt(mean_squared_error(y_test, y_pred_lgbm))
        mae_lgbm = mean_absolute_error(y_test, y_pred_lgbm)
        r2_lgbm = r2_score(y_test, y_pred_lgbm)
        
        logger.info("LightGBM Results on Validation Set:")
        logger.info(f"  R2 Score : {r2_lgbm:.4f}")
        logger.info(f"  RMSE     : {rmse_lgbm:.3f} meters")
        logger.info(f"  MAE      : {mae_lgbm:.3f} meters")

        # Log LightGBM Parameters & Metrics
        for param, val in LGBM_PARAMS.items():
            mlflow.log_param(f"lgbm_{param}", val)
        mlflow.log_metric("lgbm_R2", r2_lgbm)
        mlflow.log_metric("lgbm_RMSE_m", rmse_lgbm)
        mlflow.log_metric("lgbm_MAE_m", mae_lgbm)

        # 4. Determine the best model
        best_model_name = "LightGBM" if r2_lgbm > r2_rf else "Random Forest"
        best_model = lgbm_model if r2_lgbm > r2_rf else rf_model
        best_r2 = max(r2_lgbm, r2_rf)
        best_rmse = min(rmse_rf, rmse_lgbm)
        best_mae = min(mae_rf, mae_lgbm)
        
        logger.info(f"Selected Best Model: {best_model_name} (R2: {best_r2:.4f})")
        
        # Log Best Model Summary Parameters and Metrics
        mlflow.log_param("best_model_name", best_model_name)
        mlflow.log_metric("best_R2", best_r2)
        mlflow.log_metric("best_RMSE_m", best_rmse)
        mlflow.log_metric("best_MAE_m", best_mae)

        # Save best model to Disk
        model_path = Path(MODEL_DIR) / "best_model.joblib"
        joblib.dump(best_model, model_path)
        logger.info(f"Best model saved to {model_path}")
        
        feature_cols_path = Path(MODEL_DIR) / "feature_columns.joblib"
        joblib.dump(feature_cols, feature_cols_path)
        
        # 5. Log Model natively inside MLflow model tracking
        logger.info("Registering best model in MLflow model tracking...")
        if best_model_name == "LightGBM":
            mlflow.lightgbm.log_model(best_model, artifact_path="canopy_height_model")
        else:
            mlflow.sklearn.log_model(best_model, artifact_path="canopy_height_model")

        # 6. Plot and Save Feature Importances
        logger.info("Generating feature importance plot...")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importances in Canopy Height Estimation ({best_model_name})")
        plt.bar(range(len(importances)), importances[indices], align="center", color="teal")
        plt.xticks(range(len(importances)), [feature_cols[i] for i in indices], rotation=45, ha="right")
        plt.tight_layout()
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plot_path = Path(OUTPUT_DIR) / "feature_importances.png"
        plt.savefig(plot_path)
        plt.close()
        logger.info(f"Feature importance plot saved to {plot_path}")
        
        # Log feature importance chart as an MLflow run artifact
        mlflow.log_artifact(str(plot_path))
        logger.info("Successfully logged feature importance chart to MLflow!")
        
    metrics = {
        "best_model": best_model_name,
        "r2": best_r2,
        "rmse": best_rmse,
        "mae": best_mae
    }
    return best_model, feature_cols, metrics

if __name__ == "__main__":
    import logger_config
    logger_config.setup_logging()
    logger.info("Testing train script...")

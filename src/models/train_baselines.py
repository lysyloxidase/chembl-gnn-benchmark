import numpy as np
import os
import argparse
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import shap

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def train_baselines(features_dir):
    # Load data
    print("Loading datasets...")
    X_train = np.load(os.path.join(features_dir, "X_train.npy"))
    y_train = np.load(os.path.join(features_dir, "y_train.npy"))
    
    X_valid = np.load(os.path.join(features_dir, "X_valid.npy"))
    y_valid = np.load(os.path.join(features_dir, "y_valid.npy"))
    
    X_test = np.load(os.path.join(features_dir, "X_test.npy"))
    y_test = np.load(os.path.join(features_dir, "y_test.npy"))

    mlflow.set_experiment("ChEMBL_LOX_Benchmark")

    # ========= Random Forest =========
    print("Training Random Forest...")
    with mlflow.start_run(run_name="RandomForest_ECFP4"):
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)

        pred_valid = rf.predict(X_valid)
        rmse_val, mae_val, r2_val = eval_metrics(y_valid, pred_valid)
        
        pred_test = rf.predict(X_test)
        rmse_test, mae_test, r2_test = eval_metrics(y_test, pred_test)

        print(f"RF - Valid RMSE: {rmse_val:.3f}, Test RMSE: {rmse_test:.3f}")

        mlflow.log_params({"n_estimators": 100, "model": "RandomForest", "features": "ECFP4_2048"})
        mlflow.log_metrics({"rmse_valid": rmse_val, "mae_valid": mae_val, "r2_valid": r2_val,
                            "rmse_test": rmse_test, "mae_test": mae_test, "r2_test": r2_test})
        
        mlflow.sklearn.log_model(rf, "model")

    # ========= XGBoost =========
    print("Training XGBoost...")
    with mlflow.start_run(run_name="XGBoost_ECFP4"):
        xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42, n_jobs=-1)
        # For validation tracking in xgboost
        eval_set = [(X_train, y_train), (X_valid, y_valid)]
        xgb.fit(X_train, y_train, eval_set=eval_set, verbose=False)

        pred_valid = xgb.predict(X_valid)
        rmse_val, mae_val, r2_val = eval_metrics(y_valid, pred_valid)
        
        pred_test = xgb.predict(X_test)
        rmse_test, mae_test, r2_test = eval_metrics(y_test, pred_test)

        print(f"XGB - Valid RMSE: {rmse_val:.3f}, Test RMSE: {rmse_test:.3f}")

        mlflow.log_params({"n_estimators": 200, "lr": 0.05, "model": "XGBoost", "features": "ECFP4_2048"})
        mlflow.log_metrics({"rmse_valid": rmse_val, "mae_valid": mae_val, "r2_valid": r2_val,
                            "rmse_test": rmse_test, "mae_test": mae_test, "r2_test": r2_test})
        
        mlflow.xgboost.log_model(xgb, "model")
        
        # Feature Importance / SHAP plot for XGBoost
        print("Generating SHAP summary plot...")
        explainer = shap.TreeExplainer(xgb)
        # Generate SHAP values for validation set to keep it lightweight
        shap_values = explainer.shap_values(X_valid)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_valid, show=False)
        plt.savefig("shap_summary.png", bbox_inches='tight')
        mlflow.log_artifact("shap_summary.png")
        plt.close()
        
    print("Baseline training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features", help="Input directory with numpy features")
    args = parser.parse_args()
    train_baselines(args.features)

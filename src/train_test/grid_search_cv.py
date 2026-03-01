"""
Grid search with 5-fold CV for model training and hyperparameter tuning.
Saves best models and loss curves for each fold.
"""
import os
import json
import warnings
import itertools
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (log_loss, roc_auc_score, precision_recall_curve, auc,
                              f1_score, accuracy_score, precision_score, recall_score,
                              confusion_matrix)
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

warnings.filterwarnings('ignore')

# ============================================================================
# COMMAND LINE ARGUMENTS
# ============================================================================
parser = argparse.ArgumentParser(description='Grid search with 5-fold CV for multi-source model training.')
parser.add_argument('--source', type=str, default='all', 
                    help="Data source selection. Options: 'all' (all sources), 'us', 'us2', 'saudi', or combinations like 'us,saudi'")

# ============================================================================
# CONFIG
# ============================================================================

TRAIN_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_train.csv"
TEST_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_test.csv"
LABEL_COLS = ["resistance_nitrofurantoin", "resistance_ciprofloxacin"]

BASE_DIR = "/ibex/project/c2205/xiaoyuan/mimiciv/train"

# These will be set dynamically based on --source argument in run_grid_search_cv()
LOSS_DIR = None
MODELS_DIR = None
RESULTS_DIR = None
FEATURE_IMPORTANCE_DIR = None

# Global results storage
all_fold_results = []
all_val_predictions = []

HYPERPARAM_GRIDS = {
    "lr": {
        "C": [0.01, 0.1],
        "solver": ["liblinear", "lbfgs"],
        "penalty": ["l2"],
        "max_iter": [1000],
    },
    "xgb": {
        "n_estimators": [200, 400],
        "max_depth": [5],
        "learning_rate": [0.05],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_lambda": [1.0],
    },
    "tabnet": {
        "n_d": [8, 16],
        "n_a": [8, 16],
        "n_steps": [3, 5],
        "gamma": [1.3],
        "lambda_sparse": [1e-4],
    },
}

# ============================================================================
# UTILITIES
# ============================================================================

def filter_by_source(df, source_arg):
    """Filter dataframe by source column based on command line argument."""
    if source_arg.lower() == 'all':
        print(f"Using all data sources: {df['source'].value_counts().to_dict()}")
        return df
    
    # Parse comma-separated sources
    selected_sources = [s.strip() for s in source_arg.split(',')]
    
    # Filter dataframe
    filtered_df = df[df['source'].isin(selected_sources)].copy()
    
    print(f"Selected sources: {selected_sources}")
    print(f"Original data: {df.shape}")
    print(f"Filtered data: {filtered_df.shape}")
    print(f"Source distribution in filtered data: {filtered_df['source'].value_counts().to_dict()}")
    
    if len(filtered_df) == 0:
        print("Warning: No data found for selected sources!")
        print(f"Available sources in dataset: {df['source'].unique().tolist()}")
    
    return filtered_df

def build_base_columns(df, label):
    """Build feature column list for training, excluding the label column."""
    base_cols = [
        'organism_name', 'resistance_nitrofurantoin',
        'resistance_ciprofloxacin', 'resistance_levofloxacin',
        'previous_antibiotics_resistance_nitrofurantoin',
        'previous_antibiotics_resistance_ciprofloxacin',
        'previous_antibiotics_resistance_levofloxacin', 
        'region_name',
        'days_diff_dx', 'admission_ward', 'discharge_ward', 'LOS',
        'facilitate_name', 'days_diff_ip', 'age', 'gender', 'nationality',
        'veteran', 'race', 'department_type', 'BMI',
        'resistance_sulfamethoxazole',
        'previous_antibiotics_exposure_aminoglycoside',
        'previous_antibiotics_resistance_sulfamethoxazole',
        'previous_antibiotics_exposure_fluoroquinolone',
        'previous_antibiotics_exposure_cephalosporin',
        'previous_antibiotics_exposure_polymyxin',
        'previous_antibiotics_exposure_nitrofurantoin',
        'previous_antibiotics_exposure_carbapenem',
        *[f'note_embedding_pca_{i}' for i in range(20)],
        *[f'entity_present_pca_{i}' for i in range(20)]
    ]

    # Drop the label column from the feature list
    if label == 'resistance_nitrofurantoin':
        base_cols.remove('resistance_nitrofurantoin')
    elif label == 'resistance_ciprofloxacin':
        base_cols.remove('resistance_ciprofloxacin')

    # Filter columns to include only those present in the dataframe
    return [c for c in base_cols if c in df.columns]


def save_model_pt(model, path, model_type="default"):
    """Save model. For TabNet, use .save_model() which creates a .zip file automatically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # Handle TabNet models - they have a save_model() method that creates .zip
    if model_type == "tabnet" and hasattr(model, 'save_model'):
        # Remove .pt extension, TabNet will automatically add .zip
        save_path = path.replace('.pt', '')
        try:
            saved_filepath = model.save_model(save_path)
            print(f"    [TabNet] Model saved to: {saved_filepath}", flush=True)
        except Exception as e:
            print(f"    [TabNet] Warning: Could not save TabNet model: {str(e)[:80]}", flush=True)
    else:
        # For LR (tuple of model+scaler) and XGBoost, use torch.save()
        torch.save(model, path)

def save_loss_curves_to_csv(train_losses, val_losses, out_path):
    """Save train and val loss curves to CSV."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    max_len = max(len(train_losses) if train_losses else 0, len(val_losses) if val_losses else 0)
    train_losses = list(train_losses) if train_losses else []
    val_losses = list(val_losses) if val_losses else []
    
    # Pad with NaN if needed
    while len(train_losses) < max_len:
        train_losses.append(np.nan)
    while len(val_losses) < max_len:
        val_losses.append(np.nan)
    
    loss_df = pd.DataFrame({
        'epoch': range(len(train_losses)),
        'train_loss': train_losses,
        'val_loss': val_losses
    })
    loss_df.to_csv(out_path, index=False)
    return loss_df

def plot_train_val_curves(train_losses, val_losses, out_path, title_prefix=""):
    """Plot train and val curves together."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    train_losses = [x for x in (train_losses if train_losses else []) if not np.isnan(x)]
    val_losses = [x for x in (val_losses if val_losses else []) if not np.isnan(x)]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(train_losses) > 0:
        ax.plot(train_losses, label='Train', marker='o', linewidth=2, color='steelblue')
    if len(val_losses) > 0:
        ax.plot(val_losses, label='Validation', marker='s', linewidth=2, color='darkorange')
    ax.set_xlabel('Epoch/Iteration')
    ax.set_ylabel('Loss')
    ax.set_title(f'{title_prefix} Train/Val Loss Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)

def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    """Calculate comprehensive evaluation metrics."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'threshold': threshold,
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # Calculate AUPRC
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_pred_proba)
    metrics['auprc'] = auc(recall_arr, precision_arr)
    
    # Calculate confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
    metrics['tp'] = int(tp)
    metrics['tn'] = int(tn)
    metrics['fp'] = int(fp)
    metrics['fn'] = int(fn)
    
    return metrics

def grid_dict_to_list(grid):
    """Convert grid dict to list of param dicts."""
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    return [dict(zip(keys, v)) for v in itertools.product(*values)]

# ============================================================================
# MODEL TRAINERS WITH GRID SEARCH
# ============================================================================

def train_lr_with_grid(X_train, y_train, X_val, y_val, grid, out_prefix):
    """Train LR with grid search, return best model and losses (no curves)."""
    print("  [LR] Starting grid search...", flush=True)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    best = {"params": None, "val_loss": np.inf, "model": None, "scaler": None, "train_loss": None, "val_loss_val": None, "threshold": 0.5}

    grid_list = grid_dict_to_list(grid)
    print(f"  [LR] Testing {len(grid_list)} parameter combinations", flush=True)

    for i, params in enumerate(grid_list):
        try:
            lr = LogisticRegression(**params, random_state=42)
            lr.fit(X_train_s, y_train)
            y_tr_proba = np.clip(lr.predict_proba(X_train_s)[:, 1], 1e-7, 1 - 1e-7)
            y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
            tr_loss = log_loss(y_train, y_tr_proba)
            va_loss = log_loss(y_val, y_va_proba)
            if va_loss < best["val_loss"]:
                # Optimize threshold on validation set
                from sklearn.metrics import confusion_matrix
                best_thr, best_f1 = 0.5, -1
                for thr in np.linspace(0, 1, 100):
                    y_pred = (y_va_proba >= thr).astype(int)
                    cm = confusion_matrix(y_val, y_pred)
                    tn, fp, fn, tp = cm.ravel()
                    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
                    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
                    f1 = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0
                    if f1 > best_f1:
                        best_f1, best_thr = f1, thr
                
                best = {"params": params, "val_loss": va_loss, "model": lr, "scaler": scaler, 
                       "train_loss": tr_loss, "val_loss_val": va_loss, "threshold": best_thr}
                print(f"    [LR] Combo {i+1}/{len(grid_list)}: New best val_loss={va_loss:.4f}, threshold={best_thr:.3f}", flush=True)
        except Exception as e:
            print(f"    [LR] Combo {i+1}/{len(grid_list)} failed: {str(e)[:80]}", flush=True)

        # Save model and feature importance
    if best["model"] is not None:
        print(f"  [LR] ✓ Saved best model with train_loss={best['train_loss']:.4f}, val_loss={best['val_loss_val']:.4f}", flush=True)
        save_model_pt((best["model"], best["scaler"]), f"{out_prefix}_lr_best.pt", model_type="lr")
        
        # Save loss curve (metrics summary) for LR
        try:
            loss_curve_df = pd.DataFrame({
                'epoch': [1],
                'train_loss': [best['train_loss']],
                'val_loss': [best['val_loss_val']],
                'threshold': [best['threshold']]
            })
            loss_csv = os.path.join(RESULTS_DIR, f"{os.path.basename(out_prefix)}_lr_val_loss_curve.csv")
            loss_curve_df.to_csv(loss_csv, index=False)
            print(f"  [LR] ✓ Saved loss curve to {os.path.basename(loss_csv)}", flush=True)
        except Exception as e:
            print(f"  [LR] Warning: Could not save loss curve - {str(e)[:50]}", flush=True)
        
        # Save feature importance for LR (coefficients)
        try:
            feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': np.abs(best["model"].coef_[0]),
                'coefficient': best["model"].coef_[0]
            }).sort_values('importance', ascending=False)
            importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{os.path.basename(out_prefix)}_lr_feature_importance.csv")
            importance_df.to_csv(importance_csv, index=False)
            print(f"  [LR] ✓ Saved feature importance to {os.path.basename(importance_csv)}", flush=True)
        except Exception as e:
            print(f"  [LR] Warning: Could not save feature importance - {str(e)[:50]}", flush=True)
    else:
        print(f"  [LR] ✗ No valid model found", flush=True)
    
    return best

def train_xgb_with_grid(X_train, y_train, X_val, y_val, grid, use_gpu, out_prefix):
    """Train XGBoost with grid search, return best model, curves, and optimal threshold."""
    print("  [XGBoost] Starting grid search...", flush=True)

    best = {
        "params": None,
        "val_auc": -np.inf,
        "model": None,
        "train_loss_curve": None,
        "val_loss_curve": None,
        "train_auc_curve": None,
        "val_auc_curve": None,
        "threshold": 0.5
    }

    grid_list = grid_dict_to_list(grid)
    print(f"  [XGBoost] Testing {len(grid_list)} parameter combinations", flush=True)

    for i, params in enumerate(grid_list):
        try:
            # 基本参数 - 同时记录 logloss 和 auc
            common_params = {
                "random_state": 42,
                "eval_metric": ["logloss", "auc"],
                "early_stopping_rounds": 20,
                "use_label_encoder": False
            }
            if use_gpu:
                common_params.update({"tree_method": "gpu_hist", "gpu_id": 0})

            model = xgb.XGBClassifier(**common_params, **params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False
            )

            # 获取 train/val loss 和 AUC 曲线
            try:
                evals_result = model.evals_result()
                train_loss_full = evals_result["validation_0"]["logloss"]
                val_loss_full = evals_result["validation_1"]["logloss"]
                train_auc_full = evals_result["validation_0"]["auc"]
                val_auc_full = evals_result["validation_1"]["auc"]
            except Exception:
                train_loss_full, val_loss_full = None, None
                train_auc_full, val_auc_full = None, None

            # 使用最佳迭代轮次
            best_iter = model.best_iteration if model.best_iteration is not None else len(val_auc_full) - 1
            train_loss_curve = train_loss_full[:best_iter + 1] if train_loss_full else None
            val_loss_curve = val_loss_full[:best_iter + 1] if val_loss_full else None
            train_auc_curve = train_auc_full[:best_iter + 1] if train_auc_full else None
            val_auc_curve = val_auc_full[:best_iter + 1] if val_auc_full else None
            va_auc = val_auc_full[best_iter] if val_auc_full else 0
            va_loss = val_loss_full[best_iter] if val_loss_full else 1.0

            # 如果这个组合比当前最佳好
            if va_auc > best["val_auc"]:
                # 优化 validation threshold
                y_va_proba = model.predict_proba(X_val, iteration_range=(0, best_iter))[:, 1]
                from sklearn.metrics import confusion_matrix

                best_thr, best_f1 = 0.5, -1
                for thr in np.linspace(0, 1, 100):
                    y_pred = (y_va_proba >= thr).astype(int)
                    cm = confusion_matrix(y_val, y_pred)
                    tn, fp, fn, tp = cm.ravel()
                    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
                    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
                    f1 = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0
                    if f1 > best_f1:
                        best_f1, best_thr = f1, thr

                best = {
                    "params": params,
                    "val_auc": va_auc,
                    "val_loss": va_loss,
                    "model": model,
                    "train_loss_curve": train_loss_curve,
                    "val_loss_curve": val_loss_curve,
                    "train_auc_curve": train_auc_curve,
                    "val_auc_curve": val_auc_curve,
                    "threshold": best_thr
                }
                print(f"    [XGBoost] Combo {i+1}/{len(grid_list)}: New best val_auc={va_auc:.4f}, val_loss={va_loss:.4f}, threshold={best_thr:.3f}", flush=True)

        except Exception as e:
            print(f"    [XGBoost] Combo {i+1}/{len(grid_list)} failed: {str(e)[:80]}", flush=True)

    if best["model"] is not None:
        # 保存模型
        save_model_pt(best["model"], f"{out_prefix}_xgb_best.pt", model_type="xgb")
        n_epochs = len(best["train_loss_curve"]) if best["train_loss_curve"] else 0
        print(f"  [XGBoost] ✓ Saved best model with {n_epochs} epochs, val_auc={best['val_auc']:.4f}, val_loss={best['val_loss']:.4f}", flush=True)
        
        # Save validation loss curve for XGBoost
        try:
            if best["val_loss_curve"] and len(best["val_loss_curve"]) > 0:
                loss_curve_df = pd.DataFrame({
                    'epoch': range(1, len(best["val_loss_curve"]) + 1),
                    'train_loss': best["train_loss_curve"],
                    'val_loss': best["val_loss_curve"],
                    'train_auc': best["train_auc_curve"],
                    'val_auc': best["val_auc_curve"]
                })
                loss_csv = os.path.join(RESULTS_DIR, f"{os.path.basename(out_prefix)}_xgb_val_loss_curve.csv")
                loss_curve_df.to_csv(loss_csv, index=False)
                print(f"  [XGBoost] ✓ Saved loss curve to {os.path.basename(loss_csv)} ({len(best['val_loss_curve'])} epochs)", flush=True)
        except Exception as e:
            print(f"  [XGBoost] Warning: Could not save loss curve - {str(e)[:80]}", flush=True)
            print(f"  [XGBoost] Warning: Could not save loss curve - {str(e)[:50]}", flush=True)
        
        # Save feature importance for XGBoost
        try:
            feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
            # Get different types of importance
            importance_weight = best["model"].feature_importances_
            importance_gain = best["model"].get_booster().get_score(importance_type='gain')
            importance_cover = best["model"].get_booster().get_score(importance_type='cover')
            
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance_weight': importance_weight,
                'importance_gain': [importance_gain.get(f'f{i}', 0) for i in range(len(feature_names))],
                'importance_cover': [importance_cover.get(f'f{i}', 0) for i in range(len(feature_names))]
            }).sort_values('importance_weight', ascending=False)
            
            importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{os.path.basename(out_prefix)}_xgb_feature_importance.csv")
            importance_df.to_csv(importance_csv, index=False)
            print(f"  [XGBoost] ✓ Saved feature importance to {os.path.basename(importance_csv)}", flush=True)
        except Exception as e:
            print(f"  [XGBoost] Warning: Could not save feature importance - {str(e)[:50]}", flush=True)
    else:
        print(f"  [XGBoost] ✗ No valid model found", flush=True)

    return best

def train_tabnet_with_grid(X_train, y_train, X_val, y_val, grid, use_gpu, out_prefix):
    print(">>> ENTERED train_tabnet_with_grid()", flush=True)
    """
    Train TabNet with grid search, return best model, train/val curves, optimal threshold,
    and save full history (loss + val_auc) to CSV.
    """
    print("  [TabNet] Starting grid search...", flush=True)
    
    best = {
        "params": None,
        "val_metric": -np.inf,
        "model": None,
        "train_curve": None,
        "val_curve": None,
        "threshold": 0.5
    }

    grid_list = grid_dict_to_list(grid)
    print(f"  [TabNet] Testing {len(grid_list)} parameter combinations", flush=True)

    for i, params in enumerate(grid_list):
        try:
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Starting with params {params}", flush=True)
            import sys
            sys.stdout.flush()
            
            kwargs = {"seed": 42, "verbose": 0}
            if use_gpu:
                kwargs["device_name"] = "cuda"

            tabnet = TabNetClassifier(**kwargs, **params)

            # Fit TabNet
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Calling fit()...", flush=True)
            sys.stdout.flush()
            
            tabnet.fit(
                X_train.values, y_train.values,
                eval_set=[(X_val.values, y_val.values)],
                eval_metric=['auc'],
                max_epochs=100,  # Reduced from 100 to speed up
                patience=10,
                batch_size=512,  # Increased from 256
                drop_last=False
            )
            
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: fit() completed", flush=True)
            sys.stdout.flush()

            # Extract train/val curves from history
            # Based on official TabNet examples: history has keys like 'loss', 'val_0_auc', etc.
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Extracting history...", flush=True)
            train_loss, val_auc = [], []
            if not hasattr(tabnet, 'history') or tabnet.history is None:
                raise RuntimeError("TabNet history is missing")

            h = tabnet.history
            if isinstance(h, dict):
                h_dict = h
            elif hasattr(h, 'history') and isinstance(h.history, dict):
                h_dict = h.history
            elif hasattr(h, '__dict__') and isinstance(h.__dict__, dict):
                h_dict = h.__dict__
            else:
                raise RuntimeError("TabNet history is not dict-like")

            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: History keys: {list(h_dict.keys())}", flush=True)

            if 'loss' not in h_dict:
                raise RuntimeError("TabNet history missing 'loss'")
            train_loss = list(h_dict['loss'])
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: ✓ Extracted 'loss' with {len(train_loss)} epochs", flush=True)

            auc_key = None
            for possible_key in ['val_0_auc', 'valid_auc', 'val_auc', 'train_auc']:
                if possible_key in h_dict:
                    auc_key = possible_key
                    break

            if not auc_key:
                raise RuntimeError(f"TabNet history missing AUC key. Keys: {list(h_dict.keys())}")

            val_auc = list(h_dict[auc_key])
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: ✓ Extracted '{auc_key}' with {len(val_auc)} epochs, max={max(val_auc):.5f}", flush=True)

            # Determine best iteration (max val_auc)
            if val_auc:
                best_iter = int(np.argmax(val_auc))
                best_val_auc = val_auc[best_iter]
                best_train_loss = train_loss[:best_iter+1] if train_loss else []
                best_val_auc_curve = val_auc[:best_iter+1]
            else:
                best_iter = 0
                best_val_auc = -np.inf
                best_train_loss = []
                best_val_auc_curve = []

            # Update best model if current is better
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Checking if best (val_auc={best_val_auc:.5f} vs current_best={best['val_metric']:.5f})...", flush=True)
            if best_val_auc > best["val_metric"] and best_val_auc > -np.inf:
                # Optimize threshold using best iteration probabilities
                print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Computing predictions...", flush=True)
                proba_val = tabnet.predict_proba(X_val.values)
                y_va_proba = proba_val[:, 1] if proba_val.ndim > 1 and proba_val.shape[1] == 2 else proba_val.ravel()

                print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Optimizing threshold (50 values)...", flush=True)
                from sklearn.metrics import confusion_matrix
                best_thr, best_f1 = 0.5, -1
                y_val_np = y_val.values if hasattr(y_val, 'values') else y_val
                
                for thr in np.linspace(0, 1, 50):  # Reduced from 100 to 50
                    y_pred = (y_va_proba >= thr).astype(int)
                    cm = confusion_matrix(y_val_np, y_pred)
                    # Handle edge case where cm might not be 2x2
                    if cm.size == 4:
                        tn, fp, fn, tp = cm.ravel()
                    else:
                        # If only one class predicted, use default
                        tp = fn = tn = fp = 0
                    
                    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
                    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
                    f1 = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0
                    if f1 > best_f1:
                        best_f1, best_thr = f1, thr

                print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: Threshold optimization done", flush=True)

                best = {
                    "params": params,
                    "val_metric": best_val_auc,
                    "model": tabnet,
                    "train_curve": best_train_loss,
                    "val_curve": best_val_auc_curve,
                    "threshold": best_thr
                }

                print(f"    [TabNet] Combo {i+1}/{len(grid_list)}: New best val_auc={best_val_auc:.5f}, "
                      f"threshold={best_thr:.3f}, epochs={len(best_train_loss)}", flush=True)

        except Exception as e:
            import traceback
            print(f"    [TabNet] Combo {i+1}/{len(grid_list)} failed with error: {str(e)}", flush=True)
            print(f"    [TabNet] Full traceback:", flush=True)
            traceback.print_exc(file=None)
            raise

    if best["model"] is not None:
        # 保存模型
        save_model_pt(best["model"], f"{out_prefix}_tabnet_best", model_type="tabnet")
        print(f"  [TabNet] ✓ Saved best model with {len(best['train_curve'])} epochs, val_auc={best['val_metric']:.4f}", flush=True)
        
        # Save validation loss curve for TabNet
        try:
            if best["val_curve"] and len(best["val_curve"]) > 0:
                # Handle potential length mismatch between train_loss and val_curve
                max_len = len(best["val_curve"])
                train_loss_padded = best["train_curve"] if len(best["train_curve"]) == max_len else \
                                   list(best["train_curve"]) + [np.nan] * (max_len - len(best["train_curve"]))
                
                loss_curve_df = pd.DataFrame({
                    'epoch': range(1, len(best["val_curve"]) + 1),
                    'train_loss': train_loss_padded[:max_len],
                    'val_auc': best["val_curve"],
                    'val_loss': [1 - auc for auc in best["val_curve"]]
                })
                loss_csv = os.path.join(RESULTS_DIR, f"{os.path.basename(out_prefix)}_tabnet_val_loss_curve.csv")
                loss_curve_df.to_csv(loss_csv, index=False)
                print(f"  [TabNet] ✓ Saved loss curve to {os.path.basename(loss_csv)} ({len(best['val_curve'])} epochs)", flush=True)
            else:
                print(f"  [TabNet] Warning: No validation curve data to save", flush=True)
        except Exception as e:
            print(f"  [TabNet] Warning: Could not save loss curve - {str(e)[:80]}", flush=True)
        
        # Save feature importance for TabNet
        try:
            feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
            
            # Get TabNet feature importance (from feature_importances_)
            if hasattr(best["model"], 'feature_importances_') and best["model"].feature_importances_ is not None:
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': best["model"].feature_importances_
                }).sort_values('importance', ascending=False)
                
                importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{os.path.basename(out_prefix)}_tabnet_feature_importance.csv")
                importance_df.to_csv(importance_csv, index=False)
                print(f"  [TabNet] ✓ Saved feature importance to {os.path.basename(importance_csv)}", flush=True)
            else:
                print(f"  [TabNet] Warning: Feature importance not available", flush=True)
        except Exception as e:
            print(f"  [TabNet] Warning: Could not save feature importance - {str(e)[:50]}", flush=True)
    else:
        print(f"  [TabNet] ✗ No valid model found - all parameter combinations failed", flush=True)
        print(f"  [TabNet] Check error messages above for details on what went wrong", flush=True)

    return best

# ============================================================================
# MAIN 5-FOLD CV PIPELINE
# ============================================================================

def run_grid_search_cv(source='all'):
    """Run 5-fold CV with grid search, save best models and loss curves."""
    global LOSS_DIR, MODELS_DIR, RESULTS_DIR, FEATURE_IMPORTANCE_DIR
    # Fix: define all_fold_metrics before use
    all_fold_metrics = {}
    
    print("\n" + "="*80, flush=True)
    print("GRID SEARCH WITH 5-FOLD CROSS-VALIDATION", flush=True)
    print("="*80, flush=True)

    # Set output directories based on source parameter
    source_dir = source.replace(',', '_')
    LOSS_DIR = os.path.join(BASE_DIR, source_dir, "loss")
    MODELS_DIR = os.path.join(BASE_DIR, source_dir, "models")
    RESULTS_DIR = os.path.join(BASE_DIR, source_dir, "results")
    FEATURE_IMPORTANCE_DIR = os.path.join(BASE_DIR, source_dir, "feature_importance")
    
    print(f"  Source: {source}", flush=True)
    print(f"  Output directory: {os.path.join(BASE_DIR, source_dir)}", flush=True)

    print("\n[1/4] Loading training data...", flush=True)
    df_train = pd.read_csv(TRAIN_PATH)
    print(f"  ✓ Original training data shape: {df_train.shape}", flush=True)

    # Filter by source if specified
    df_train = filter_by_source(df_train, source)
    if len(df_train) == 0:
        print("ERROR: No data available after source filtering. Exiting.")
        return

    feature_cols = build_base_columns(df_train, LABEL_COLS[0])  # Use the first label for initial feature column building
    print(f"  ✓ Loaded {len(feature_cols)} features", flush=True)
    
    df_train[feature_cols] = df_train[feature_cols].fillna(-1)

    use_gpu = torch.cuda.is_available()
    print(f"  ✓ GPU available: {use_gpu}", flush=True)
    if use_gpu:
        print(f"    GPU Name: {torch.cuda.get_device_name(0)}", flush=True)

    # Create output directories
    for d in [LOSS_DIR, MODELS_DIR, RESULTS_DIR, FEATURE_IMPORTANCE_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"  ✓ Created output directories", flush=True)

    # Collect global best params for all models and labels
    global_best_params = {}
    for label_idx, label_name in enumerate(LABEL_COLS):
        print(f"\n{'='*80}", flush=True)
        print(f"[{label_idx+2}/4] Processing label: {label_name}", flush=True)
        print('='*80, flush=True)

        df_tr_lab = df_train[df_train[label_name].notna()].copy()
        # Ensure labels are binary {0,1}
        df_tr_lab = df_tr_lab[df_tr_lab[label_name].isin([0, 1])].copy()

        y_all = df_tr_lab[label_name].astype(int)
        feature_cols_for_label = [c for c in feature_cols if c != label_name]
        X_all = df_tr_lab[feature_cols_for_label]

        print(f"Train set: {len(X_all)} samples", flush=True)
        print(f"Label distribution: {dict(y_all.value_counts())}", flush=True)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        # Storage for grid search results across all folds
        grid_search_results = {}  # {model_type: {param_combo: [fold_results]}}
        fold_data = {}  # {fold_num: {'X_tr', 'X_val', 'y_tr', 'y_val', 'indices'}}
        
        # Step 1: Prepare fold splits
        print(f"\nPreparing 5-fold splits...")
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_all)):
            fold_num = fold_idx + 1
            fold_data[fold_num] = {
                'X_tr': X_all.iloc[train_idx],
                'X_val': X_all.iloc[val_idx],
                'y_tr': y_all.iloc[train_idx],
                'y_val': y_all.iloc[val_idx],
                'train_idx': train_idx,
                'val_idx': val_idx
            }
            print(f"  Fold {fold_num}: train={len(train_idx)}, val={len(val_idx)}")
        
        # Step 2: Grid search across all folds (WITH MODEL STORAGE)
        print(f"\n{'='*80}")
        print("STEP 2: Grid search with model storage (single training pass)")
        print('='*80)
        
        for model_type in ["lr", "xgb", "tabnet"]:
            print(f"\n[{model_type.upper()}] Grid search across 5 folds...")
            grid_list = grid_dict_to_list(HYPERPARAM_GRIDS[model_type])
            grid_search_results[model_type] = {}
            
            for param_idx, params in enumerate(grid_list):
                print(f"\n  Param combo {param_idx+1}/{len(grid_list)}: {params}")
                fold_results = []
                fold_models_storage = {}  # Store trained models for this param combo
                
                for fold_num in range(1, 6):
                    fold_info = fold_data[fold_num]
                    X_tr, X_val = fold_info['X_tr'], fold_info['X_val']
                    y_tr, y_val = fold_info['y_tr'], fold_info['y_val']
                    
                    try:
                        if model_type == "lr":
                            scaler = StandardScaler()
                            X_train_s = scaler.fit_transform(X_tr)
                            X_val_s = scaler.transform(X_val)
                            
                            lr = LogisticRegression(**params, random_state=42)
                            lr.fit(X_train_s, y_tr)
                            y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
                            va_loss = log_loss(y_val, y_va_proba)
                            va_auc = roc_auc_score(y_val, y_va_proba)
                            
                        elif model_type == "xgb":
                            common_params = {
                                "random_state": 42,
                                "eval_metric": ["logloss", "auc"],
                                "early_stopping_rounds": 20,
                                "use_label_encoder": False
                            }
                            if use_gpu:
                                common_params.update({"tree_method": "gpu_hist", "gpu_id": 0})
                            
                            model = xgb.XGBClassifier(**common_params, **params)
                            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                            
                            y_va_proba = model.predict_proba(X_val)[:, 1]
                            va_loss = log_loss(y_val, y_va_proba)
                            va_auc = roc_auc_score(y_val, y_va_proba)
                            
                        else:  # tabnet
                            kwargs = {"seed": 42, "verbose": 0}
                            if use_gpu:
                                kwargs["device_name"] = "cuda"
                            
                            tabnet = TabNetClassifier(**kwargs, **params)
                            tabnet.fit(
                                X_tr.values, y_tr.values,
                                eval_set=[(X_val.values, y_val.values)],
                                eval_metric=['auc'],
                                max_epochs=100,
                                patience=10,
                                batch_size=512,
                                drop_last=False
                            )
                            
                            y_va_proba = tabnet.predict_proba(X_val.values)[:, 1]
                            va_loss = log_loss(y_val, y_va_proba)
                            va_auc = roc_auc_score(y_val, y_va_proba)
                        
                        fold_results.append({
                            'fold': fold_num,
                            'val_auc': va_auc,
                            'val_loss': va_loss
                        })
                        print(f"    Fold {fold_num}: AUC={va_auc:.4f}, Loss={va_loss:.4f}")
                        
                    except Exception as e:
                        print(f"    Fold {fold_num} failed: {str(e)[:50]}")
                        continue
                
                # Calculate mean AUC for this parameter combo
                if fold_results:
                    mean_auc = np.mean([r['val_auc'] for r in fold_results])
                    std_auc = np.std([r['val_auc'] for r in fold_results])
                    grid_search_results[model_type][str(params)] = {
                        'params': params,
                        'fold_results': fold_results,
                        'mean_auc': mean_auc,
                        'std_auc': std_auc
                    }
                    print(f"  Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
        
        # Step 3: Select best parameters and train final models
        print(f"\n{'='*80}")
        print("Selecting best parameters and training final models...")
        print('='*80)
        
        best_params_dict = {}
        # For collecting global best params for this label
        global_best_params[label_name] = {}
        
        for model_type in ["lr", "xgb", "tabnet"]:
            if not grid_search_results[model_type]:
                continue
            # Find best parameters by mean AUC
            best_result = max(grid_search_results[model_type].values(), key=lambda x: x['mean_auc'])
            best_params = best_result['params']
            mean_auc = best_result['mean_auc']
            std_auc = best_result['std_auc']
            print(f"\n[{model_type.upper()}] Best params with mean AUC={mean_auc:.4f} ± {std_auc:.4f}")
            print(f"  Params: {best_params}")
            best_params_dict[model_type] = {
                'params': best_params,
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'threshold': 0.5
            }
            # Save to global_best_params for this label/model
            global_best_params[label_name][model_type] = {
                'params': best_params,
                'mean_auc': mean_auc,
                'std_auc': std_auc
            }
            
            # Train and save models for all 5 folds with best parameters
            for fold_num in range(1, 6):
                fold_info = fold_data[fold_num]
                X_tr, X_val = fold_info['X_tr'], fold_info['X_val']
                y_tr, y_val = fold_info['y_tr'], fold_info['y_val']
                
                fold_tag = f"{label_name}_fold{fold_num}"
                out_prefix = os.path.join(MODELS_DIR, fold_tag)
                
                try:
                    if model_type == "lr":
                        scaler = StandardScaler()
                        X_train_s = scaler.fit_transform(X_tr)
                        X_val_s = scaler.transform(X_val)
                        
                        lr = LogisticRegression(**best_params, random_state=42)
                        lr.fit(X_train_s, y_tr)
                        y_tr_proba = np.clip(lr.predict_proba(X_train_s)[:, 1], 1e-7, 1 - 1e-7)
                        y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
                        
                        tr_loss = log_loss(y_tr, y_tr_proba)
                        va_loss = log_loss(y_val, y_va_proba)
                        va_auc = roc_auc_score(y_val, y_va_proba)
                        
                        # Optimize threshold
                        from sklearn.metrics import confusion_matrix, f1_score
                        best_thr, best_f1 = 0.5, -1
                        for thr in np.linspace(0, 1, 100):
                            y_pred = (y_va_proba >= thr).astype(int)
                            try:
                                f1 = f1_score(y_val, y_pred)
                                if f1 > best_f1:
                                    best_f1, best_thr = f1, thr
                            except:
                                pass
                        
                        # Save model
                        save_model_pt((lr, scaler), f"{out_prefix}_lr_best.pt", model_type="lr")
                        
                        # Save loss curve
                        loss_df = pd.DataFrame({
                            'epoch': [1],
                            'train_loss': [tr_loss],
                            'val_loss': [va_loss],
                            'threshold': [best_thr]
                        })
                        loss_csv = os.path.join(RESULTS_DIR, f"{fold_tag}_lr_val_loss_curve.csv")
                        loss_df.to_csv(loss_csv, index=False)
                        
                        # Save feature importance
                        try:
                            feature_names = X_tr.columns.tolist() if hasattr(X_tr, 'columns') else [f"feature_{i}" for i in range(X_tr.shape[1])]
                            importance_df = pd.DataFrame({
                                'feature': feature_names,
                                'importance': np.abs(lr.coef_[0]),
                                'coefficient': lr.coef_[0]
                            }).sort_values('importance', ascending=False)
                            importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_lr_feature_importance.csv")
                            importance_df.to_csv(importance_csv, index=False)
                        except:
                            pass
                        
                        print(f"  Fold {fold_num}: AUC={va_auc:.4f}, Loss={va_loss:.4f}, Threshold={best_thr:.3f}")
                        
                        # Update best_params_dict for this fold
                        best_params_dict[f"{model_type}_fold{fold_num}"] = {
                            'train_loss': tr_loss,
                            'val_loss': va_loss,
                            'val_auc': va_auc,
                            'threshold': best_thr
                        }
                    
                    elif model_type == "xgb":
                        common_params = {
                            "random_state": 42,
                            "eval_metric": ["logloss", "auc"],
                            "early_stopping_rounds": 20,
                            "use_label_encoder": False
                        }
                        if use_gpu:
                            common_params.update({"tree_method": "gpu_hist", "gpu_id": 0})
                        
                        model = xgb.XGBClassifier(**common_params, **best_params)
                        model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)
                        
                        evals_result = model.evals_result()
                        train_loss = evals_result["validation_0"]["logloss"]
                        val_loss = evals_result["validation_1"]["logloss"]
                        val_auc_curve = evals_result["validation_1"]["auc"]
                        
                        best_iter = model.best_iteration if model.best_iteration else len(val_loss) - 1
                        va_loss = val_loss[best_iter]
                        va_auc = val_auc_curve[best_iter]
                        
                        # Optimize threshold
                        y_va_proba = model.predict_proba(X_val)[:, 1]
                        from sklearn.metrics import confusion_matrix, f1_score
                        best_thr, best_f1 = 0.5, -1
                        for thr in np.linspace(0, 1, 100):
                            y_pred = (y_va_proba >= thr).astype(int)
                            try:
                                f1 = f1_score(y_val, y_pred)
                                if f1 > best_f1:
                                    best_f1, best_thr = f1, thr
                            except:
                                pass
                        
                        # Save model
                        save_model_pt(model, f"{out_prefix}_xgb_best.pt", model_type="xgb")
                        
                        # Save loss curve
                        loss_df = pd.DataFrame({
                            'epoch': range(1, len(val_loss[:best_iter+1]) + 1),
                            'train_loss': train_loss[:best_iter+1],
                            'val_loss': val_loss[:best_iter+1],
                            'val_auc': val_auc_curve[:best_iter+1]
                        })
                        loss_csv = os.path.join(RESULTS_DIR, f"{fold_tag}_xgb_val_loss_curve.csv")
                        loss_df.to_csv(loss_csv, index=False)
                        
                        # Save feature importance
                        try:
                            feature_names = X_tr.columns.tolist() if hasattr(X_tr, 'columns') else [f"feature_{i}" for i in range(X_tr.shape[1])]
                            importance_df = pd.DataFrame({
                                'feature': feature_names,
                                'importance': model.feature_importances_
                            }).sort_values('importance', ascending=False)
                            importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_xgb_feature_importance.csv")
                            importance_df.to_csv(importance_csv, index=False)
                        except:
                            pass
                        
                        print(f"  Fold {fold_num}: AUC={va_auc:.4f}, Loss={va_loss:.4f}, Threshold={best_thr:.3f}")
                        
                        best_params_dict[f"{model_type}_fold{fold_num}"] = {
                            'val_loss': va_loss,
                            'val_auc': va_auc,
                            'threshold': best_thr
                        }
                    
                    else:  # tabnet
                        kwargs = {"seed": 42, "verbose": 0}
                        if use_gpu:
                            kwargs["device_name"] = "cuda"
                        
                        tabnet = TabNetClassifier(**kwargs, **best_params)
                        tabnet.fit(
                            X_tr.values, y_tr.values,
                            eval_set=[(X_val.values, y_val.values)],
                            eval_metric=['auc'],
                            max_epochs=100,
                            patience=10,
                            batch_size=512,
                            drop_last=False
                        )
                        
                        h = tabnet.history
                        if isinstance(h, dict):
                            h_dict = h
                        elif hasattr(h, 'history'):
                            h_dict = h.history
                        else:
                            h_dict = h.__dict__
                        
                        val_auc = list(h_dict.get('val_0_auc', h_dict.get('valid_auc', [])))
                        best_iter = int(np.argmax(val_auc)) if val_auc else 0
                        va_auc = val_auc[best_iter] if val_auc else 0
                        
                        y_va_proba = tabnet.predict_proba(X_val.values)[:, 1]
                        va_loss = log_loss(y_val, y_va_proba)
                        
                        # Optimize threshold
                        from sklearn.metrics import confusion_matrix, f1_score
                        best_thr, best_f1 = 0.5, -1
                        for thr in np.linspace(0, 1, 100):
                            y_pred = (y_va_proba >= thr).astype(int)
                            try:
                                f1 = f1_score(y_val, y_pred)
                                if f1 > best_f1:
                                    best_f1, best_thr = f1, thr
                            except:
                                pass
                        
                        # Save model
                        save_model_pt(tabnet, f"{out_prefix}_tabnet_best", model_type="tabnet")
                        
                        # Save loss curve
                        loss_df = pd.DataFrame({
                            'epoch': range(1, len(val_auc[:best_iter+1]) + 1),
                            'val_auc': val_auc[:best_iter+1]
                        })
                        loss_csv = os.path.join(RESULTS_DIR, f"{fold_tag}_tabnet_val_loss_curve.csv")
                        loss_df.to_csv(loss_csv, index=False)
                        
                        # Save feature importance
                        try:
                            if hasattr(tabnet, 'feature_importances_'):
                                feature_names = X_tr.columns.tolist() if hasattr(X_tr, 'columns') else [f"feature_{i}" for i in range(X_tr.shape[1])]
                                importance_df = pd.DataFrame({
                                    'feature': feature_names,
                                    'importance': tabnet.feature_importances_
                                }).sort_values('importance', ascending=False)
                                importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_tabnet_feature_importance.csv")
                                importance_df.to_csv(importance_csv, index=False)
                        except:
                            pass
                        
                        print(f"  Fold {fold_num}: AUC={va_auc:.4f}, Loss={va_loss:.4f}, Threshold={best_thr:.3f}")
                        
                        best_params_dict[f"{model_type}_fold{fold_num}"] = {
                            'val_auc': va_auc,
                            'threshold': best_thr
                        }
                
                except Exception as e:
                    print(f"  Fold {fold_num} failed: {str(e)[:80]}")
                    continue
        
        # Step 4: Save best parameters with evaluation metrics
        print(f"\nSaving best parameters with evaluation metrics...")
        
        # Re-evaluate all fold-models with best parameters to get full metrics
        all_fold_metrics = {}  # {model_type: {fold_num: metrics_dict}}
        
        # Temperary: only do LR and XGB to save time
        for model_type in ["lr", "xgb", "tabnet"]:
            if model_type not in best_params_dict:
                continue
                
            best_info = best_params_dict[model_type]
            best_params = best_info['params']
            all_fold_metrics[model_type] = {}
            
            print(f"  [{model_type.upper()}] Computing evaluation metrics for 5 folds...")
            
            for fold_num in range(1, 6):
                fold_info = fold_data[fold_num]
                X_tr, X_val = fold_info['X_tr'], fold_info['X_val']
                y_tr, y_val = fold_info['y_tr'], fold_info['y_val']
                
                fold_key = f"{model_type}_fold{fold_num}"
                
                try:
                    # Get predictions and compute metrics
                    if model_type == "lr":
                        scaler = StandardScaler()
                        X_train_s = scaler.fit_transform(X_tr)
                        X_val_s = scaler.transform(X_val)
                        
                        lr = LogisticRegression(**best_params, random_state=42)
                        lr.fit(X_train_s, y_tr)
                        y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
                        
                        # Get best threshold stored
                        if fold_key in best_params_dict:
                            best_thr = best_params_dict[fold_key].get('threshold', 0.5)
                        else:
                            best_thr = 0.5
                        
                    elif model_type == "xgb":
                        common_params = {
                            "random_state": 42,
                            "eval_metric": ["logloss", "auc"],
                            "early_stopping_rounds": 20,
                            "use_label_encoder": False
                        }
                        if use_gpu:
                            common_params.update({"tree_method": "gpu_hist", "gpu_id": 0})
                        
                        model = xgb.XGBClassifier(**common_params, **best_params)
                        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                        y_va_proba = model.predict_proba(X_val)[:, 1]
                        
                        if fold_key in best_params_dict:
                            best_thr = best_params_dict[fold_key].get('threshold', 0.5)
                        else:
                            best_thr = 0.5
                        
                    else:  # tabnet
                        kwargs = {"seed": 42, "verbose": 0}
                        if use_gpu:
                            kwargs["device_name"] = "cuda"
                        
                        tabnet = TabNetClassifier(**kwargs, **best_params)
                        tabnet.fit(
                            X_tr.values, y_tr.values,
                            eval_set=[(X_val.values, y_val.values)],
                            eval_metric=['auc'],
                            max_epochs=100,
                            patience=10,
                            batch_size=512,
                            drop_last=False
                        )
                        y_va_proba = tabnet.predict_proba(X_val.values)[:, 1]
                        
                        if fold_key in best_params_dict:
                            best_thr = best_params_dict[fold_key].get('threshold', 0.5)
                        else:
                            best_thr = 0.5
                    
                    # Calculate comprehensive metrics
                    fold_metrics = calculate_metrics(y_val, y_va_proba, threshold=best_thr)
                    all_fold_metrics[model_type][fold_num] = fold_metrics
                    
                    print(f"    Fold {fold_num}: AUC={fold_metrics['roc_auc']:.4f}, F1={fold_metrics['f1']:.4f}, Acc={fold_metrics['accuracy']:.4f}")
                    
                except Exception as e:
                    print(f"    Fold {fold_num} metrics failed: {str(e)[:50]}")
                    continue
        
        # Save best parameters with aggregated metrics
        for model_type in ["lr", "xgb", "tabnet"]:
            if model_type not in best_params_dict:
                continue
                
            best_info = best_params_dict[model_type]
            
            # Aggregate metrics across all 5 folds
            fold_metrics_list = all_fold_metrics.get(model_type, {})
            
            if fold_metrics_list:
                # Calculate mean and std for each metric across folds
                metric_keys = ['roc_auc', 'accuracy', 'precision', 'recall', 'f1', 'auprc', 
                              'sensitivity', 'specificity', 'ppv', 'npv']
                
                aggregated_metrics = {}
                for metric_key in metric_keys:
                    values = [fold_metrics_list[fold_num].get(metric_key, 0) 
                             for fold_num in range(1, 6) if fold_num in fold_metrics_list]
                    if values:
                        aggregated_metrics[f'{metric_key}_mean'] = float(np.mean(values))
                        aggregated_metrics[f'{metric_key}_std'] = float(np.std(values))
                
                # Create final JSON with parameters and metrics
                best_json = {
                    'params': best_info['params'],
                    'mean_auc': float(best_info['mean_auc']),
                    'std_auc': float(best_info['std_auc']),
                    'threshold': float(best_info['threshold']),
                    'evaluation_metrics': aggregated_metrics,
                    'per_fold_metrics': {
                        f'fold_{fold_num}': fold_metrics_list[fold_num] 
                        for fold_num in range(1, 6) if fold_num in fold_metrics_list
                    }
                }
                
                # Convert numpy floats to Python floats for JSON serialization
                def convert_to_serializable(obj):
                    if isinstance(obj, dict):
                        return {k: convert_to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, (np.floating, np.ndarray)):
                        return float(obj)
                    return obj
                
                best_json = convert_to_serializable(best_json)
                
                params_json = os.path.join(RESULTS_DIR, f"{label_name}_best_params_{model_type}.json")
                with open(params_json, 'w') as f:
                    json.dump(best_json, f, indent=2)
                print(f"  ✓ Saved: {os.path.basename(params_json)} with evaluation metrics")
                
                # Save evaluation metrics as CSV
                try:
                    # Create metrics dataframe from all folds
                    metrics_rows = []
                    
                    for fold_num in range(1, 6):
                        if fold_num in fold_metrics_list:
                            fold_metrics = fold_metrics_list[fold_num]
                            row = {
                                'fold': fold_num,
                                'threshold': fold_metrics.get('threshold', 0.5),
                                'roc_auc': fold_metrics.get('roc_auc', 0),
                                'auprc': fold_metrics.get('auprc', 0),
                                'accuracy': fold_metrics.get('accuracy', 0),
                                'precision': fold_metrics.get('precision', 0),
                                'recall': fold_metrics.get('recall', 0),
                                'f1': fold_metrics.get('f1', 0),
                                'sensitivity': fold_metrics.get('sensitivity', 0),
                                'specificity': fold_metrics.get('specificity', 0),
                                'ppv': fold_metrics.get('ppv', 0),
                                'npv': fold_metrics.get('npv', 0),
                                'tp': fold_metrics.get('tp', 0),
                                'tn': fold_metrics.get('tn', 0),
                                'fp': fold_metrics.get('fp', 0),
                                'fn': fold_metrics.get('fn', 0)
                            }
                            metrics_rows.append(row)
                    
                    # Add aggregated row with mean and std
                    if metrics_rows:
                        agg_row = {
                            'fold': 'MEAN',
                            'threshold': np.mean([r['threshold'] for r in metrics_rows]),
                            'roc_auc': aggregated_metrics.get('roc_auc_mean', 0),
                            'auprc': aggregated_metrics.get('auprc_mean', 0),
                            'accuracy': aggregated_metrics.get('accuracy_mean', 0),
                            'precision': aggregated_metrics.get('precision_mean', 0),
                            'recall': aggregated_metrics.get('recall_mean', 0),
                            'f1': aggregated_metrics.get('f1_mean', 0),
                            'sensitivity': aggregated_metrics.get('sensitivity_mean', 0),
                            'specificity': aggregated_metrics.get('specificity_mean', 0),
                            'ppv': aggregated_metrics.get('ppv_mean', 0),
                            'npv': aggregated_metrics.get('npv_mean', 0),
                            'tp': '-',
                            'tn': '-',
                            'fp': '-',
                            'fn': '-'
                        }
                        metrics_rows.append(agg_row)
                        
                        std_row = {
                            'fold': 'STD',
                            'threshold': np.std([r['threshold'] for r in metrics_rows[:-1]]),
                            'roc_auc': aggregated_metrics.get('roc_auc_std', 0),
                            'auprc': aggregated_metrics.get('auprc_std', 0),
                            'accuracy': aggregated_metrics.get('accuracy_std', 0),
                            'precision': aggregated_metrics.get('precision_std', 0),
                            'recall': aggregated_metrics.get('recall_std', 0),
                            'f1': aggregated_metrics.get('f1_std', 0),
                            'sensitivity': aggregated_metrics.get('sensitivity_std', 0),
                            'specificity': aggregated_metrics.get('specificity_std', 0),
                            'ppv': aggregated_metrics.get('ppv_std', 0),
                            'npv': aggregated_metrics.get('npv_std', 0),
                            'tp': '-',
                            'tn': '-',
                            'fp': '-',
                            'fn': '-'
                        }
                        metrics_rows.append(std_row)
                    
                    # Save to CSV
                    metrics_df = pd.DataFrame(metrics_rows)
                    metrics_csv = os.path.join(RESULTS_DIR, f"{label_name}_evaluation_metrics_{model_type}.csv")
                    metrics_df.to_csv(metrics_csv, index=False)
                    print(f"  ✓ Saved: {os.path.basename(metrics_csv)}")
                    
                except Exception as e:
                    print(f"  ⚠ Warning: Could not save metrics CSV - {str(e)[:50]}")
        
        # Save consolidated parameters for all folds
        consolidated_params = {}
        for fold_num in range(1, 6):
            fold_tag = f"{label_name}_fold{fold_num}"
            consolidated_params[fold_tag] = {}
            
            for model_type in ["lr", "xgb", "tabnet"]:
                if model_type in best_params_dict:
                    base_info = best_params_dict[model_type]
                    fold_key = f"{model_type}_fold{fold_num}"
                    
                    consolidated_params[fold_tag][model_type] = {
                        'params': base_info['params'],
                        'threshold': base_info['threshold'],
                        'mean_auc': base_info['mean_auc'],
                        'std_auc': base_info['std_auc']
                    }
                    
                    if fold_key in best_params_dict:
                        consolidated_params[fold_tag][model_type].update(best_params_dict[fold_key])
        
        source_suffix = f"_source_{source.replace(',', '_')}" if source != "all" else ""
        consolidated_file = os.path.join(RESULTS_DIR, f"best_parameters_all_folds{source_suffix}.json")
        with open(consolidated_file, 'w') as f:
            json.dump(consolidated_params, f, indent=2)
        print(f"  ✓ Saved consolidated: {os.path.basename(consolidated_file)}")

    # Save global best params for each model and label
    os.makedirs(RESULTS_DIR, exist_ok=True)
    global_best_params_path = os.path.join(RESULTS_DIR, "all_best_params.json")
    with open(global_best_params_path, "w") as f:
        json.dump(global_best_params, f, indent=2)
    print(f"All global best parameters saved to: {global_best_params_path}", flush=True)

    print("\n" + "="*80, flush=True)
    print("GRID SEARCH COMPLETED SUCCESSFULLY", flush=True)
    print("="*80 + "\n", flush=True)
    print("Results saved to:", RESULTS_DIR, flush=True)
    print("Models saved to:", MODELS_DIR, flush=True)
    print("Feature importance saved to:", FEATURE_IMPORTANCE_DIR, flush=True)

if __name__ == "__main__":
    # Parse command-line arguments
    args = parser.parse_args()
    
    # Run grid search with specified source filter
    run_grid_search_cv(source=args.source)

"""
Train separate dataset models using best parameters from grid search.
Trains models on each specified dataset (us, us2, saudi) with 5-fold CV.
Uses best parameters learned from grid search on combined data.
Saves models, loss curves, feature importance, and evaluation metrics per fold.
"""
import os
import json
import warnings
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import traceback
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
parser = argparse.ArgumentParser(description='Train separate dataset models using best parameters from grid search.')
parser.add_argument('--dataset', type=str, default='us', 
                    help="Dataset to train on. Options: 'us', 'us2', 'saudi', or comma-separated combinations")
parser.add_argument('--best_params_source', type=str, default='us_saudi_us2',
                    help="Source folder containing best parameters from grid search (e.g., 'us_saudi_us2')")
parser.add_argument('--atb', type=str, default='resistance_nitrofurantoin', 
                    help="Antibiotic to train on. Options: 'resistance_nitrofurantoin', 'resistance_ciprofloxacin'")

# ============================================================================
# CONFIG
# ============================================================================

TRAIN_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_train.csv"

ALL_LABELS = ["resistance_nitrofurantoin", "resistance_ciprofloxacin"]
VALID_DATASETS = {"us", "us2", "saudi"}

BASE_TRAIN_DIR = "/ibex/project/c2205/xiaoyuan/mimiciv/train"
BEST_PARAMS_DIR = None  # Will be set dynamically
TRAIN_OUTPUT_DIR = None  # Will be set dynamically
LOSS_DIR = None
MODELS_DIR = None
RESULTS_DIR = None  # Points to grid search results directory (for loading best params)
OUTPUT_RESULTS_DIR = None  # Points to output results directory (for saving training results)
FEATURE_IMPORTANCE_DIR = None

# ============================================================================
# UTILITIES
# ============================================================================

def filter_by_dataset(df, dataset):
    """Filter dataframe to single dataset."""
    filtered_df = df[df['source'] == dataset].copy()
    print(f"Dataset: {dataset}")
    print(f"Filtered data shape: {filtered_df.shape}")
    print(f"Label distribution:")
    for label in ALL_LABELS:
        if label in filtered_df.columns:
            print(f"  {label}: {dict(filtered_df[label].value_counts())}")
    
    if len(filtered_df) == 0:
        print(f"Warning: No data found for dataset '{dataset}'!")
        print(f"Available datasets: {df['source'].unique().tolist()}")
    
    return filtered_df


def parse_dataset_argument(dataset_arg):
    """Parse --dataset argument into a validated list of dataset names."""
    if isinstance(dataset_arg, str):
        raw_values = [token.strip() for token in dataset_arg.split(',')]
    else:
        raw_values = [str(dataset_arg).strip()]

    dataset_list = [val for val in raw_values if val]
    if not dataset_list:
        dataset_list = ['us']

    normalized = []
    invalid = []
    for value in dataset_list:
        if value not in VALID_DATASETS:
            invalid.append(value)
        else:
            normalized.append(value)

    if invalid:
        print(f"Warning: Ignoring invalid dataset(s): {invalid}. Allowed values: {sorted(VALID_DATASETS)}", flush=True)

    if not normalized:
        raise ValueError("No valid datasets provided after parsing --dataset argument.")

    return normalized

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

    if label == 'resistance_nitrofurantoin':
        base_cols.remove('resistance_nitrofurantoin')
    elif label == 'resistance_ciprofloxacin':
        base_cols.remove('resistance_ciprofloxacin')

    return [c for c in base_cols if c in df.columns]

def save_model_pt(model, path, model_type="default"):
    """Save model. For TabNet, use .save_model() which creates a .zip file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if model_type == "tabnet" and hasattr(model, 'save_model'):
        save_path = path.replace('.pt', '')
        try:
            saved_filepath = model.save_model(save_path)
            print(f"    [TabNet] Model saved to: {saved_filepath}", flush=True)
        except Exception as e:
            print(f"    [TabNet] Warning: Could not save TabNet model: {str(e)[:80]}", flush=True)
    else:
        torch.save(model, path)

def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    """Calculate comprehensive evaluation metrics."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    metrics = {
        'threshold': threshold,
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_pred_proba)
    metrics['auprc'] = auc(recall_arr, precision_arr)
    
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

def load_best_params(label_name, model_type):
    """Load best parameters from grid search results."""
    params_file = os.path.join(RESULTS_DIR, f"{label_name}_best_params_{model_type}.json")
    
    if not os.path.exists(params_file):
        print(f"  Warning: Best params file not found: {params_file}", flush=True)
        return None
    
    try:
        with open(params_file, 'r') as f:
            params_data = json.load(f)
        
        best_params = params_data.get('params', {})
        threshold = params_data.get('threshold', 0.5)
        print(f"    ✓ Loaded best params from grid search", flush=True)
        print(f"      Params: {best_params}", flush=True)
        print(f"      Threshold: {threshold:.3f}", flush=True)
        
        return {'params': best_params, 'threshold': threshold}
    
    except Exception as e:
        print(f"  Error loading best params: {str(e)[:80]}", flush=True)
        return None

# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_lr_with_params(X_train, y_train, X_val, y_val, params, threshold=0.5):
    """Train LR with specified parameters."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    
    lr = LogisticRegression(**params, random_state=42)
    lr.fit(X_train_s, y_train)
    
    y_tr_proba = np.clip(lr.predict_proba(X_train_s)[:, 1], 1e-7, 1 - 1e-7)
    y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
    
    tr_loss = log_loss(y_train, y_tr_proba)
    va_loss = log_loss(y_val, y_va_proba)
    
    return {
        'model': (lr, scaler),
        'train_proba': y_tr_proba,
        'val_proba': y_va_proba,
        'train_loss': tr_loss,
        'val_loss': va_loss,
        'threshold': threshold
    }

def train_xgb_with_params(X_train, y_train, X_val, y_val, params, use_gpu, threshold=0.5):
    """Train XGBoost with specified parameters."""
    common_params = {
        "random_state": 42,
        "eval_metric": ["logloss", "auc"],
        "early_stopping_rounds": 20,
        "use_label_encoder": False
    }
    if use_gpu:
        common_params.update({"tree_method": "gpu_hist", "gpu_id": 0})
    
    model = xgb.XGBClassifier(**common_params, **params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    
    evals_result = model.evals_result()
    train_loss = evals_result["validation_0"]["logloss"]
    val_loss = evals_result["validation_1"]["logloss"]
    val_auc_curve = evals_result["validation_1"]["auc"]
    
    best_iter = model.best_iteration if model.best_iteration else len(val_loss) - 1
    
    y_tr_proba = model.predict_proba(X_train)[:, 1]
    y_va_proba = model.predict_proba(X_val)[:, 1]
    
    return {
        'model': model,
        'train_proba': y_tr_proba,
        'val_proba': y_va_proba,
        'train_loss': train_loss[:best_iter+1],
        'val_loss': val_loss[:best_iter+1],
        'val_auc_curve': val_auc_curve[:best_iter+1],
        'threshold': threshold
    }

def train_tabnet_with_params(X_train, y_train, X_val, y_val, params, use_gpu, threshold=0.5):
    """Train TabNet with specified parameters."""
    kwargs = {"seed": 42, "verbose": 0}
    if use_gpu:
        kwargs["device_name"] = "cuda"
    
    tabnet = TabNetClassifier(**kwargs, **params)
    tabnet.fit(
        X_train.values, y_train.values,
        eval_set=[(X_val.values, y_val.values)],
        eval_metric=['auc'],
        max_epochs=100,
        patience=10,
        batch_size=512,
        drop_last=False
    )
    
    h = tabnet.history if hasattr(tabnet, 'history') else None
    if isinstance(h, dict):
        h_container = h
    elif hasattr(h, 'history'):
        h_container = h.history
    elif h is not None:
        h_container = h.__dict__
    else:
        h_container = {}

    def _fetch_history_series(container, key_candidates):
        for key in key_candidates:
            if isinstance(container, dict) and key in container:
                return list(container[key])
            if hasattr(container, key):
                value = getattr(container, key)
                if value is not None:
                    return list(value)
            if hasattr(container, '__dict__') and key in container.__dict__:
                return list(container.__dict__[key])
        return []

    val_auc_full = _fetch_history_series(h_container, ['val_auc', 'val_0_auc', 'valid_auc'])
    train_loss_full = _fetch_history_series(h_container, ['loss'])
    best_iter = int(np.argmax(val_auc_full)) if val_auc_full else 0
    if val_auc_full:
        val_auc_curve = val_auc_full[:best_iter + 1]
        if train_loss_full:
            train_loss_curve = train_loss_full[:len(val_auc_curve)]
        else:
            train_loss_curve = []
    else:
        val_auc_curve = []
        train_loss_curve = train_loss_full
    
    y_tr_proba = tabnet.predict_proba(X_train.values)[:, 1]
    y_va_proba = tabnet.predict_proba(X_val.values)[:, 1]
    
    return {
        'model': tabnet,
        'train_proba': y_tr_proba,
        'val_proba': y_va_proba,
        'val_auc_curve': val_auc_curve,
        'train_loss_curve': train_loss_curve,
        'threshold': threshold
    }

# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def run_train_separate_cv(dataset='us', best_params_source='us_saudi_us2', atb='resistance_nitrofurantoin'):
    """Train models on separate dataset using best parameters from grid search.
    
    Args:
        dataset: Dataset to train on ('us', 'us2', 'saudi')
        best_params_source: Source folder for best parameters
        atb: Antibiotic label name ('resistance_nitrofurantoin' or 'resistance_ciprofloxacin')
    """
    global LOSS_DIR, MODELS_DIR, RESULTS_DIR, OUTPUT_RESULTS_DIR, FEATURE_IMPORTANCE_DIR, BEST_PARAMS_DIR, TRAIN_OUTPUT_DIR
    
    # Use the label name directly
    label_name = atb
    
    print("\n" + "="*80, flush=True)
    print("DEBUG: Function parameters received (inside run_train_separate_cv)", flush=True)
    print("="*80, flush=True)
    print(f"  dataset parameter = '{dataset}'", flush=True)
    print(f"  best_params_source parameter = '{best_params_source}'", flush=True)
    print(f"  atb parameter = '{atb}'", flush=True)
    print(f"  → label_name = '{label_name}'", flush=True)
    print("="*80, flush=True)
    
    print("\n" + "="*80, flush=True)
    print("TRAIN SEPARATE DATASET WITH BEST PARAMETERS", flush=True)
    print("="*80, flush=True)
    print(f"Dataset: {dataset}", flush=True)
    print(f"Antibiotic: {label_name}", flush=True)
    print(f"Best params source: {best_params_source}", flush=True)

    # Set directories with antibiotic name
    BEST_PARAMS_DIR = os.path.join(BASE_TRAIN_DIR, best_params_source, "results")
    # Extract short name for directory
    atb_short = 'nit' if 'nitrofurantoin' in label_name else 'cip'
    TRAIN_OUTPUT_DIR = os.path.join(BASE_TRAIN_DIR, "train_separate_datasets", f"{dataset}_{atb_short}")
    LOSS_DIR = os.path.join(TRAIN_OUTPUT_DIR, "loss")
    MODELS_DIR = os.path.join(TRAIN_OUTPUT_DIR, "models")
    FEATURE_IMPORTANCE_DIR = os.path.join(TRAIN_OUTPUT_DIR, "feature_importance")
    
    # CRITICAL: Set RESULTS_DIR to grid search results directory (for loading best params)
    # This is where load_best_params() function will look for parameter files
    RESULTS_DIR = BEST_PARAMS_DIR
    
    # Separate output results directory for saving training results
    OUTPUT_RESULTS_DIR = os.path.join(TRAIN_OUTPUT_DIR, "results")
    
    print(f"  Output directory: {TRAIN_OUTPUT_DIR}", flush=True)
    print(f"  Best params from: {BEST_PARAMS_DIR}", flush=True)

    # Create output directories
    for d in [LOSS_DIR, MODELS_DIR, OUTPUT_RESULTS_DIR, FEATURE_IMPORTANCE_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"  ✓ Created output directories", flush=True)

    # Load training data
    print("\n[1/3] Loading training data...", flush=True)
    df_train = pd.read_csv(TRAIN_PATH)
    print(f"  ✓ Original training data shape: {df_train.shape}", flush=True)

    # Filter to single dataset
    df_train = filter_by_dataset(df_train, dataset)
    if len(df_train) == 0:
        print("ERROR: No data available for dataset. Exiting.")
        return

    feature_cols = build_base_columns(df_train, label_name)
    print(f"  ✓ Loaded {len(feature_cols)} features", flush=True)
    
    df_train[feature_cols] = df_train[feature_cols].fillna(-1)

    use_gpu = torch.cuda.is_available()
    print(f"  ✓ GPU available: {use_gpu}", flush=True)
    if use_gpu:
        print(f"    GPU Name: {torch.cuda.get_device_name(0)}", flush=True)

    # Process specified label only
    print(f"\n{'='*80}", flush=True)
    print(f"Processing label: {label_name}", flush=True)
    print('='*80, flush=True)

    df_tr_lab = df_train[df_train[label_name].notna()].copy()
    df_tr_lab = df_tr_lab[df_tr_lab[label_name].isin([0, 1])].copy()

    y_all = df_tr_lab[label_name].astype(int)
    feature_cols_for_label = [c for c in feature_cols if c != label_name]
    X_all = df_tr_lab[feature_cols_for_label]

    print(f"Train set: {len(X_all)} samples", flush=True)
    print(f"Label distribution: {dict(y_all.value_counts())}", flush=True)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Train models with best parameters
    all_fold_metrics = {}
    
    for model_type in ["lr", "xgb", "tabnet"]:
        print(f"\n[{model_type.upper()}] Loading best parameters...", flush=True)
        
        # Load best params from grid search
        best_params_info = load_best_params(label_name, model_type)
        if not best_params_info:
            print(f"  ✗ Could not load best parameters for {model_type}, skipping")
            continue
        
        best_params = best_params_info['params']
        best_threshold = best_params_info['threshold']
        
        all_fold_metrics[model_type] = {}
        fold_metrics_list = []

        # Train 5-fold models
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_all)):
            fold_num = fold_idx + 1
            X_tr, X_val = X_all.iloc[train_idx], X_all.iloc[val_idx]
            y_tr, y_val = y_all.iloc[train_idx], y_all.iloc[val_idx]

            fold_tag = f"{label_name}_fold{fold_num}"
            out_prefix = os.path.join(MODELS_DIR, fold_tag)

            print(f"\n  Fold {fold_num}/5:")
            
            try:
                if model_type == "lr":
                    result = train_lr_with_params(X_tr, y_tr, X_val, y_val, best_params, best_threshold)
                    
                    # Save model
                    save_model_pt(result['model'], f"{out_prefix}_lr_best.pt", model_type="lr")
                    
                    # Save loss curve
                    loss_df = pd.DataFrame({
                        'epoch': [1],
                        'train_loss': [result['train_loss']],
                        'val_loss': [result['val_loss']],
                        'threshold': [result['threshold']]
                    })
                    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{fold_tag}_lr_val_loss_curve.csv")
                    loss_df.to_csv(loss_csv, index=False)
                    
                    # Save feature importance
                    try:
                        feature_names = X_tr.columns.tolist()
                        lr_model = result['model'][0]
                        importance_df = pd.DataFrame({
                            'feature': feature_names,
                            'importance': np.abs(lr_model.coef_[0]),
                            'coefficient': lr_model.coef_[0]
                        }).sort_values('importance', ascending=False)
                        importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_lr_feature_importance.csv")
                        importance_df.to_csv(importance_csv, index=False)
                    except:
                        pass
                    
                    # Calculate metrics
                    fold_metrics = calculate_metrics(y_val, result['val_proba'], best_threshold)
                    all_fold_metrics[model_type][fold_num] = fold_metrics
                    fold_metrics_list.append(fold_metrics)
                    
                    print(f"    ✓ AUC={fold_metrics['roc_auc']:.4f}, F1={fold_metrics['f1']:.4f}, Loss={result['val_loss']:.4f}")
                
                elif model_type == "xgb":
                    result = train_xgb_with_params(X_tr, y_tr, X_val, y_val, best_params, use_gpu, best_threshold)
                    
                    # Save model
                    save_model_pt(result['model'], f"{out_prefix}_xgb_best.pt", model_type="xgb")
                    
                    # Save loss curve
                    loss_df = pd.DataFrame({
                        'epoch': range(1, len(result['val_loss']) + 1),
                        'train_loss': result['train_loss'],
                        'val_loss': result['val_loss'],
                        'val_auc': result['val_auc_curve']
                    })
                    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{fold_tag}_xgb_val_loss_curve.csv")
                    loss_df.to_csv(loss_csv, index=False)
                    
                    # Save feature importance
                    try:
                        feature_names = X_tr.columns.tolist()
                        importance_df = pd.DataFrame({
                            'feature': feature_names,
                            'importance': result['model'].feature_importances_
                        }).sort_values('importance', ascending=False)
                        importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_xgb_feature_importance.csv")
                        importance_df.to_csv(importance_csv, index=False)
                    except:
                        pass
                    
                    # Calculate metrics
                    fold_metrics = calculate_metrics(y_val, result['val_proba'], best_threshold)
                    all_fold_metrics[model_type][fold_num] = fold_metrics
                    fold_metrics_list.append(fold_metrics)
                    
                    print(f"    ✓ AUC={fold_metrics['roc_auc']:.4f}, F1={fold_metrics['f1']:.4f}, Loss={result['val_loss'][-1]:.4f}")
                
                else:  # tabnet
                    result = train_tabnet_with_params(X_tr, y_tr, X_val, y_val, best_params, use_gpu, best_threshold)
                    
                    # Save model
                    save_model_pt(result['model'], f"{out_prefix}_tabnet_best", model_type="tabnet")
                    
                    # Save loss curve
                    val_auc = result['val_auc_curve']
                    train_loss_curve = result.get('train_loss_curve', [])
                    curve_len = max(len(val_auc), len(train_loss_curve))
                    if curve_len == 0:
                        curve_len = 1
                    rows = []
                    include_train_loss = bool(train_loss_curve)
                    for idx in range(curve_len):
                        row = {'epoch': idx + 1}
                        if include_train_loss:
                            if idx < len(train_loss_curve):
                                row['train_loss'] = train_loss_curve[idx]
                            else:
                                row['train_loss'] = train_loss_curve[-1]
                        val_auc_val = 0.0
                        if val_auc:
                            if idx < len(val_auc):
                                val_auc_val = val_auc[idx]
                            else:
                                val_auc_val = val_auc[-1]
                        row['val_auc'] = val_auc_val
                        row['val_loss'] = 1 - val_auc_val
                        rows.append(row)
                    loss_df = pd.DataFrame(rows)
                    
                    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{fold_tag}_tabnet_val_loss_curve.csv")
                    loss_df.to_csv(loss_csv, index=False)
                    
                    # Save feature importance
                    try:
                        feature_names = X_tr.columns.tolist()
                        if hasattr(result['model'], 'feature_importances_'):
                            importance_df = pd.DataFrame({
                                'feature': feature_names,
                                'importance': result['model'].feature_importances_
                            }).sort_values('importance', ascending=False)
                            importance_csv = os.path.join(FEATURE_IMPORTANCE_DIR, f"{fold_tag}_tabnet_feature_importance.csv")
                            importance_df.to_csv(importance_csv, index=False)
                    except:
                        pass
                    
                    # Calculate metrics
                    fold_metrics = calculate_metrics(y_val, result['val_proba'], best_threshold)
                    all_fold_metrics[model_type][fold_num] = fold_metrics
                    fold_metrics_list.append(fold_metrics)
                    
                    best_auc = max(result['val_auc_curve']) if result['val_auc_curve'] else 0
                    print(f"    ✓ AUC={fold_metrics['roc_auc']:.4f}, F1={fold_metrics['f1']:.4f}, Max_AUC={best_auc:.4f}")
            
            except Exception as e:
                print(f"    ✗ Fold {fold_num} failed: {str(e)[:80]}")
                traceback.print_exc()
                continue
        
        # Save aggregated metrics for this model
        if fold_metrics_list:
            metrics_rows = []
            
            for fold_num in range(1, 6):
                if fold_num in all_fold_metrics[model_type]:
                    fold_metrics = all_fold_metrics[model_type][fold_num]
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
            
            # Add aggregated row
            if metrics_rows:
                metric_keys = ['roc_auc', 'auprc', 'accuracy', 'precision', 'recall', 'f1',
                              'sensitivity', 'specificity', 'ppv', 'npv']
                
                agg_row = {'fold': 'MEAN', 'threshold': np.mean([r['threshold'] for r in metrics_rows])}
                for metric_key in metric_keys:
                    values = [r[metric_key] for r in metrics_rows]
                    agg_row[metric_key] = np.mean(values)
                agg_row.update({'tp': '-', 'tn': '-', 'fp': '-', 'fn': '-'})
                metrics_rows.append(agg_row)
                
                std_row = {'fold': 'STD', 'threshold': np.std([r['threshold'] for r in metrics_rows[:-1]])}
                for metric_key in metric_keys:
                    values = [r[metric_key] for r in metrics_rows[:-1]]
                    std_row[metric_key] = np.std(values)
                std_row.update({'tp': '-', 'tn': '-', 'fp': '-', 'fn': '-'})
                metrics_rows.append(std_row)
            
                # Save to CSV
                metrics_df = pd.DataFrame(metrics_rows)
                metrics_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{label_name}_evaluation_metrics_{model_type}.csv")
                metrics_df.to_csv(metrics_csv, index=False)
                print(f"  ✓ Saved evaluation metrics to {os.path.basename(metrics_csv)}")

    print("\n" + "="*80, flush=True)
    print("TRAINING COMPLETED SUCCESSFULLY", flush=True)
    print("="*80 + "\n", flush=True)
    print("Results saved to:", OUTPUT_RESULTS_DIR, flush=True)
    print("Models saved to:", MODELS_DIR, flush=True)
    print("Loss curves saved to:", LOSS_DIR, flush=True)
    print("Feature importance saved to:", FEATURE_IMPORTANCE_DIR, flush=True)

    return {
        'dataset': dataset,
        'label': label_name,
        'train_output_dir': TRAIN_OUTPUT_DIR,
        'results_dir': OUTPUT_RESULTS_DIR,
        'models_dir': MODELS_DIR,
        'loss_dir': LOSS_DIR,
        'feature_importance_dir': FEATURE_IMPORTANCE_DIR
    }

if __name__ == "__main__":
    args = parser.parse_args()
    
    # DEBUG: Show parsed arguments
    print("\n" + "="*80)
    print("DEBUG: Arguments received from command line")
    print("="*80)
    print(f"  raw args.dataset = '{args.dataset}'")
    print(f"  args.best_params_source = '{args.best_params_source}'")
    print(f"  args.atb = '{args.atb}'")
    print("="*80 + "\n")

    try:
        dataset_list = parse_dataset_argument(args.dataset)
    except ValueError as exc:
        print(f"ERROR: {exc}", flush=True)
        sys.exit(1)

    summaries = []
    print(f"Datasets to train: {dataset_list}", flush=True)
    for dataset_name in dataset_list:
        print(f"\n>>> Starting training for dataset '{dataset_name}'", flush=True)
        summary = run_train_separate_cv(dataset=dataset_name, best_params_source=args.best_params_source, atb=args.atb)
        if summary:
            summaries.append(summary)

    if summaries:
        print("\n" + "="*80, flush=True)
        print("SUMMARY OF ALL DATASETS", flush=True)
        print("="*80, flush=True)
        for idx, item in enumerate(summaries, start=1):
            print(f"[{idx}] Dataset: {item['dataset']} | Label: {item['label']}", flush=True)
            print(f"    Output root : {item['train_output_dir']}", flush=True)
            print(f"    Models      : {item['models_dir']}", flush=True)
            print(f"    Results     : {item['results_dir']}", flush=True)
            print(f"    Loss curves : {item['loss_dir']}", flush=True)
            print(f"    Feature imp.: {item['feature_importance_dir']}", flush=True)

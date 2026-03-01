#!/usr/bin/env python3
"""Train models on a combined set of datasets (e.g., "us,us2").
The script reuses the best hyper-parameters discovered during grid search
and writes all artifacts into a single output folder named after the
concatenated dataset list (e.g., train_separate_datasets/us_us2_nit/).
"""
import argparse
import json
import os
import sys
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings = __import__("warnings")
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
TRAIN_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_train.csv"
ALL_LABELS = ["resistance_nitrofurantoin", "resistance_ciprofloxacin"]
VALID_DATASETS = {"us", "us2", "saudi"}
BASE_TRAIN_DIR = "/ibex/project/c2205/xiaoyuan/mimiciv/train"

# ---------------------------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train on combined datasets using grid-search best params.")
parser.add_argument('--dataset', type=str, default='us,us2',
                    help="Datasets to include, e.g. 'us,us2' or 'saudi,us,us2'")
parser.add_argument('--best_params_source', type=str, default='us_saudi_us2',
                    help="Folder containing best params JSON files")
parser.add_argument('--atb', type=str, default='resistance_nitrofurantoin',
                    help="Target label (resistance_nitrofurantoin or resistance_ciprofloxacin)")

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def parse_dataset_list(arg_value):
    tokens = [token.strip() for token in arg_value.split(',') if token.strip()]
    if not tokens:
        tokens = ['us']
    normalized = []
    invalid = []
    for item in tokens:
        if item not in VALID_DATASETS:
            invalid.append(item)
        else:
            normalized.append(item)
    if invalid:
        print(f"Warning: ignoring invalid dataset(s): {invalid}. Allowed: {sorted(VALID_DATASETS)}", flush=True)
    if not normalized:
        raise ValueError("No valid datasets supplied.")
    return normalized

def filter_by_datasets(df, datasets):
    filtered = df[df['source'].isin(datasets)].copy()
    print(f"Selected datasets: {datasets}")
    print(f"Filtered data shape: {filtered.shape}")
    for label in ALL_LABELS:
        if label in filtered.columns:
            print(f"  {label}: {dict(filtered[label].value_counts())}")
    if filtered.empty:
        raise RuntimeError(f"No rows found for datasets {datasets}")
    return filtered

def build_base_columns(df, label):
    base_cols = [
        'organism_name', 'resistance_nitrofurantoin',
        'resistance_ciprofloxacin', 'resistance_levofloxacin',
        'previous_antibiotics_resistance_nitrofurantoin',
        'previous_antibiotics_resistance_ciprofloxacin',
        'previous_antibiotics_resistance_levofloxacin',
        'region_name', 'days_diff_dx', 'admission_ward', 'discharge_ward', 'LOS',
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
    return [col for col in base_cols if col in df.columns]

def save_model_pt(model, path, model_type="default"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if model_type == "tabnet" and hasattr(model, 'save_model'):
        save_path = path.replace('.pt', '')
        saved_path = model.save_model(save_path)
        print(f"    [TabNet] Model saved to: {saved_path}", flush=True)
    else:
        torch.save(model, path)

def calculate_metrics(y_true, y_pred_proba, threshold):
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_pred_proba)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'threshold': threshold,
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auprc': auc(recall_arr, precision_arr),
        'sensitivity': tp / (tp + fn) if (tp + fn) else 0,
        'specificity': tn / (tn + fp) if (tn + fp) else 0,
        'ppv': tp / (tp + fp) if (tp + fp) else 0,
        'npv': tn / (tn + fn) if (tn + fn) else 0,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }

def load_best_params(results_dir, label_name, model_type):
    path = os.path.join(results_dir, f"{label_name}_best_params_{model_type}.json")
    if not os.path.exists(path):
        print(f"  Warning: missing best params file {path}")
        return None
    with open(path, 'r') as f:
        data = json.load(f)
    return {'params': data.get('params', {}), 'threshold': data.get('threshold', 0.5)}

# ---------------------------------------------------------------------------
# TRAINERS (same as existing script)
# ---------------------------------------------------------------------------

def train_lr_with_params(X_tr, y_tr, X_val, y_val, params, threshold):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    model = LogisticRegression(**params, random_state=42)
    model.fit(X_tr_s, y_tr)
    return {
        'model': (model, scaler),
        'train_loss': log_loss(y_tr, model.predict_proba(X_tr_s)[:, 1]),
        'val_loss': log_loss(y_val, model.predict_proba(X_val_s)[:, 1]),
        'val_proba': np.clip(model.predict_proba(X_val_s)[:, 1], 1e-7, 1-1e-7),
        'threshold': threshold
    }

def train_xgb_with_params(X_tr, y_tr, X_val, y_val, params, use_gpu, threshold):
    common = {
        'random_state': 42,
        'eval_metric': ['logloss', 'auc'],
        'early_stopping_rounds': 20,
        'use_label_encoder': False
    }
    if use_gpu:
        common.update({'tree_method': 'gpu_hist', 'gpu_id': 0})
    model = xgb.XGBClassifier(**common, **params)
    model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)
    evals = model.evals_result()
    best_iter = model.best_iteration if model.best_iteration is not None else len(evals['validation_1']['logloss']) - 1
    return {
        'model': model,
        'train_loss': evals['validation_0']['logloss'][:best_iter+1],
        'val_loss': evals['validation_1']['logloss'][:best_iter+1],
        'val_auc_curve': evals['validation_1']['auc'][:best_iter+1],
        'val_proba': model.predict_proba(X_val)[:, 1],
        'threshold': threshold
    }

def train_tabnet_with_params(X_tr, y_tr, X_val, y_val, params, use_gpu, threshold):
    kwargs = {'seed': 42, 'verbose': 0}
    if use_gpu:
        kwargs['device_name'] = 'cuda'
    model = TabNetClassifier(**kwargs, **params)
    model.fit(
        X_tr.values, y_tr.values,
        eval_set=[(X_val.values, y_val.values)],
        eval_metric=['auc'],
        max_epochs=100,
        patience=10,
        batch_size=512,
        drop_last=False
    )
    history = model.history if hasattr(model, 'history') else None
    if isinstance(history, dict):
        history_container = history
    elif hasattr(history, 'history'):
        history_container = history.history
    elif history is not None:
        history_container = history.__dict__
    else:
        history_container = {}

    def _fetch_history_sequence(container, key_candidates):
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

    val_auc_full = _fetch_history_sequence(history_container, ['val_auc', 'val_0_auc', 'valid_auc'])
    train_loss_full = _fetch_history_sequence(history_container, ['loss'])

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
    return {
        'model': model,
        'val_auc_curve': val_auc_curve,
        'train_loss_curve': train_loss_curve,
        'val_proba': model.predict_proba(X_val.values)[:, 1],
        'threshold': threshold
    }

# ---------------------------------------------------------------------------
# MAIN ROUTINE
# ---------------------------------------------------------------------------

def main():
    args = parser.parse_args()
    print("="*80)
    print("TRAIN COMBINED DATASETS")
    print("="*80)
    print(f"raw --dataset: {args.dataset}")
    print(f"best_params_source: {args.best_params_source}")
    print(f"antibiotic: {args.atb}")
    print("="*80)

    datasets = parse_dataset_list(args.dataset)
    print(f"Datasets to combine: {datasets}")

    best_params_dir = os.path.join(BASE_TRAIN_DIR, args.best_params_source, 'results')
    atb_short = 'nit' if 'nitrofurantoin' in args.atb else 'cip'
    dataset_slug = '_'.join(datasets)
    output_root = os.path.join(BASE_TRAIN_DIR, 'train_separate_datasets', f"{dataset_slug}_{atb_short}")
    loss_dir = os.path.join(output_root, 'loss')
    models_dir = os.path.join(output_root, 'models')
    feature_dir = os.path.join(output_root, 'feature_importance')
    results_dir = os.path.join(output_root, 'results')
    for directory in [loss_dir, models_dir, feature_dir, results_dir]:
        os.makedirs(directory, exist_ok=True)
    print(f"Output root: {output_root}")

    df = pd.read_csv(TRAIN_PATH)
    df = filter_by_datasets(df, datasets)

    label_name = args.atb
    feature_cols = build_base_columns(df, label_name)
    df[feature_cols] = df[feature_cols].fillna(-1)
    label_df = df[df[label_name].isin([0, 1])].copy()
    y_all = label_df[label_name].astype(int)
    X_all = label_df[[col for col in feature_cols if col != label_name]]
    print(f"Training rows: {len(X_all)} | Positive count: {y_all.sum()} | Negative count: {(1 - y_all).sum()}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    use_gpu = torch.cuda.is_available()

    for model_type in ['lr', 'xgb', 'tabnet']:
        print(f"\n[{model_type.upper()}] Loading best params...")
        best_info = load_best_params(best_params_dir, label_name, model_type)
        if not best_info:
            print(f"  Skipping {model_type} (no params)")
            continue
        params = best_info['params']
        threshold = best_info['threshold']

        fold_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_all), start=1):
            X_tr, X_val = X_all.iloc[train_idx], X_all.iloc[val_idx]
            y_tr, y_val = y_all.iloc[train_idx], y_all.iloc[val_idx]
            fold_tag = f"{label_name}_fold{fold_idx}"
            out_prefix = os.path.join(models_dir, fold_tag)
            print(f"  Fold {fold_idx}/5")

            try:
                if model_type == 'lr':
                    result = train_lr_with_params(X_tr, y_tr, X_val, y_val, params, threshold)
                    save_model_pt(result['model'], f"{out_prefix}_lr_best.pt", 'lr')
                    loss_df = pd.DataFrame({'epoch': [1], 'train_loss': [result['train_loss']], 'val_loss': [result['val_loss']], 'threshold': [threshold]})
                    loss_df.to_csv(os.path.join(results_dir, f"{fold_tag}_lr_val_loss_curve.csv"), index=False)
                    coef = result['model'][0].coef_[0]
                    feat_df = pd.DataFrame({'feature': X_tr.columns.tolist(), 'importance': np.abs(coef), 'coefficient': coef}).sort_values('importance', ascending=False)
                    feat_df.to_csv(os.path.join(feature_dir, f"{fold_tag}_lr_feature_importance.csv"), index=False)
                    val_proba = result['val_proba']

                elif model_type == 'xgb':
                    result = train_xgb_with_params(X_tr, y_tr, X_val, y_val, params, use_gpu, threshold)
                    save_model_pt(result['model'], f"{out_prefix}_xgb_best.pt", 'xgb')
                    curve_df = pd.DataFrame({
                        'epoch': range(1, len(result['val_loss']) + 1),
                        'train_loss': result['train_loss'],
                        'val_loss': result['val_loss'],
                        'val_auc': result['val_auc_curve']
                    })
                    curve_df.to_csv(os.path.join(results_dir, f"{fold_tag}_xgb_val_loss_curve.csv"), index=False)
                    feat_df = pd.DataFrame({'feature': X_tr.columns.tolist(), 'importance': result['model'].feature_importances_}).sort_values('importance', ascending=False)
                    feat_df.to_csv(os.path.join(feature_dir, f"{fold_tag}_xgb_feature_importance.csv"), index=False)
                    val_proba = result['val_proba']

                else:
                    result = train_tabnet_with_params(X_tr, y_tr, X_val, y_val, params, use_gpu, threshold)
                    save_model_pt(result['model'], f"{out_prefix}_tabnet_best", 'tabnet')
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
                    curve_df = pd.DataFrame(rows)
                    curve_df.to_csv(os.path.join(results_dir, f"{fold_tag}_tabnet_val_loss_curve.csv"), index=False)
                    if hasattr(result['model'], 'feature_importances_'):
                        feat_df = pd.DataFrame({'feature': X_tr.columns.tolist(), 'importance': result['model'].feature_importances_}).sort_values('importance', ascending=False)
                        feat_df.to_csv(os.path.join(feature_dir, f"{fold_tag}_tabnet_feature_importance.csv"), index=False)
                    val_proba = result['val_proba']

                metrics = calculate_metrics(y_val, val_proba, threshold)
                fold_metrics.append(metrics)
                print(f"    AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}")

            except Exception as err:
                print(f"    Fold {fold_idx} failed: {err}")
                traceback.print_exc()

        if fold_metrics:
            metrics_df = pd.DataFrame(fold_metrics)
            metrics_df.insert(0, 'fold', list(range(1, len(metrics_df) + 1)))
            metrics_df.to_csv(os.path.join(results_dir, f"{label_name}_evaluation_metrics_{model_type}.csv"), index=False)
            print(f"  Saved metrics summary for {model_type}")

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Output root: {output_root}")
    print(f"Models dir:  {models_dir}")
    print(f"Results dir: {results_dir}")
    print(f"Loss dir:    {loss_dir}")
    print(f"Feature dir: {feature_dir}")


if __name__ == '__main__':
    main()

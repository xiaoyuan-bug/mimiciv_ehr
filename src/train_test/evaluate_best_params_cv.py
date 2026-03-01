"""
Evaluation CV: Use best parameters from grid search to evaluate on 5-fold CV.
For each antibiotic and model type, use the 5 fold parameters as candidates,
and evaluate each with a fresh 5-fold CV (no grid search, just evaluation).
"""
import os
import json
import warnings
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, confusion_matrix
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================

TRAIN_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_train.csv"
BASE_DIR = "/ibex/project/c2205/xiaoyuan/mimiciv/train"
SOURCE = "us_saudi_us2"

# Input: best params from grid search
INPUT_RESULTS_DIR = os.path.join(BASE_DIR, SOURCE, "results")

# Output: evaluation results
OUTPUT_BASE_DIR = os.path.join(BASE_DIR, SOURCE, "evaluate_cv")
OUTPUT_MODELS_DIR = os.path.join(OUTPUT_BASE_DIR, "models")
OUTPUT_RESULTS_DIR = os.path.join(OUTPUT_BASE_DIR, "results")
OUTPUT_LOSS_DIR = os.path.join(OUTPUT_BASE_DIR, "loss")
OUTPUT_FEATURE_IMPORTANCE_DIR = os.path.join(OUTPUT_BASE_DIR, "feature_importance")

LABEL_COLS = ["resistance_nitrofurantoin", "resistance_ciprofloxacin"]
MODEL_TYPES = ["LR", "XGBoost", "TabNet"]

# ============================================================================
# UTILITIES
# ============================================================================

def filter_by_source(df, source_arg):
    """Filter dataframe by source column."""
    selected_sources = [s.strip() for s in source_arg.split(',')]
    filtered_df = df[df['source'].isin(selected_sources)].copy()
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

    if label == 'resistance_nitrofurantoin':
        base_cols.remove('resistance_nitrofurantoin')
    elif label == 'resistance_ciprofloxacin':
        base_cols.remove('resistance_ciprofloxacin')

    return [c for c in base_cols if c in df.columns]

def save_model_pt(model, path, model_type="default"):
    """Save model."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if model_type == "tabnet" and hasattr(model, 'save_model'):
        save_path = path.replace('.pt', '')
        try:
            saved_filepath = model.save_model(save_path)
            print(f"      Model saved: {os.path.basename(saved_filepath)}", flush=True)
        except Exception as e:
            print(f"      Warning: Could not save model: {str(e)[:50]}", flush=True)
    else:
        torch.save(model, path)
        print(f"      Model saved: {os.path.basename(path)}", flush=True)

# ============================================================================
# MODEL EVALUATION FUNCTIONS
# ============================================================================

def evaluate_lr_with_params(X_train, y_train, X_val, y_val, params, threshold, out_prefix):
    """Evaluate LR with given parameters."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    lr = LogisticRegression(**params, random_state=42)
    lr.fit(X_train_s, y_train)
    
    y_tr_proba = np.clip(lr.predict_proba(X_train_s)[:, 1], 1e-7, 1 - 1e-7)
    y_va_proba = np.clip(lr.predict_proba(X_val_s)[:, 1], 1e-7, 1 - 1e-7)
    
    tr_loss = log_loss(y_train, y_tr_proba)
    va_loss = log_loss(y_val, y_va_proba)
    
    # Save model
    save_model_pt((lr, scaler), f"{out_prefix}_lr.pt", model_type="lr")
    
    # Save loss curve
    loss_df = pd.DataFrame({
        'epoch': [1],
        'train_loss': [tr_loss],
        'val_loss': [va_loss],
        'threshold': [threshold]
    })
    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{os.path.basename(out_prefix)}_lr_loss_curve.csv")
    loss_df.to_csv(loss_csv, index=False)
    
    # Save feature importance for LR (coefficients)
    try:
        feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': np.abs(lr.coef_[0]),
            'coefficient': lr.coef_[0]
        }).sort_values('importance', ascending=False)
        # Extract antibiotic, param_source_fold and eval_fold from out_prefix
        # out_prefix format: {label_name}_paramset{source_fold}_evalfold{eval_fold}
        prefix_parts = os.path.basename(out_prefix).split('_')
        antibiotic = '_'.join(prefix_parts[:2])  # e.g., resistance_ciprofloxacin
        param_fold = prefix_parts[2].replace('paramset', '')  # extract param fold number
        eval_fold = prefix_parts[3].replace('evalfold', '')  # extract eval fold number
        importance_csv = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, f"{antibiotic}_paramset{param_fold}_evalfold_{eval_fold}_lr_feature_importance.csv")
        importance_df.to_csv(importance_csv, index=False)
    except Exception as e:
        pass
    
    # Calculate metrics with threshold
    y_pred = (y_va_proba >= threshold).astype(int)
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'train_loss': tr_loss,
        'val_loss': va_loss,
        'threshold': threshold,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'model': (lr, scaler)
    }

def evaluate_xgb_with_params(X_train, y_train, X_val, y_val, params, threshold, use_gpu, out_prefix):
    """Evaluate XGBoost with given parameters."""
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

    # Get metrics
    evals_result = model.evals_result()
    train_loss_full = evals_result["validation_0"]["logloss"]
    val_loss_full = evals_result["validation_1"]["logloss"]
    train_auc_full = evals_result["validation_0"]["auc"]
    val_auc_full = evals_result["validation_1"]["auc"]

    best_iter = model.best_iteration if model.best_iteration is not None else len(val_auc_full) - 1
    train_loss_curve = train_loss_full[:best_iter + 1]
    val_loss_curve = val_loss_full[:best_iter + 1]
    train_auc_curve = train_auc_full[:best_iter + 1]
    val_auc_curve = val_auc_full[:best_iter + 1]

    # Save model
    save_model_pt(model, f"{out_prefix}_xgb.pt", model_type="xgb")
    
    # Save loss curve
    loss_df = pd.DataFrame({
        'epoch': range(1, len(val_loss_curve) + 1),
        'train_loss': train_loss_curve,
        'val_loss': val_loss_curve,
        'train_auc': train_auc_curve,
        'val_auc': val_auc_curve
    })
    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{os.path.basename(out_prefix)}_xgb_loss_curve.csv")
    loss_df.to_csv(loss_csv, index=False)
    
    # Save feature importance for XGBoost
    try:
        feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
        importance_weight = model.feature_importances_
        importance_gain = model.get_booster().get_score(importance_type='gain')
        importance_cover = model.get_booster().get_score(importance_type='cover')
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance_weight': importance_weight,
            'importance_gain': [importance_gain.get(f'f{i}', 0) for i in range(len(feature_names))],
            'importance_cover': [importance_cover.get(f'f{i}', 0) for i in range(len(feature_names))]
        }).sort_values('importance_weight', ascending=False)
        
        # Extract antibiotic, param_source_fold and eval_fold from out_prefix
        # out_prefix format: {label_name}_paramset{source_fold}_evalfold{eval_fold}
        prefix_parts = os.path.basename(out_prefix).split('_')
        antibiotic = '_'.join(prefix_parts[:2])  # e.g., resistance_ciprofloxacin
        param_fold = prefix_parts[2].replace('paramset', '')  # extract param fold number
        eval_fold = prefix_parts[3].replace('evalfold', '')  # extract eval fold number
        importance_csv = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, f"{antibiotic}_paramset{param_fold}_evalfold_{eval_fold}_xgb_feature_importance.csv")
        importance_df.to_csv(importance_csv, index=False)
    except Exception as e:
        pass
    
    # Calculate metrics with threshold
    y_va_proba = model.predict_proba(X_val, iteration_range=(0, best_iter))[:, 1]
    y_pred = (y_va_proba >= threshold).astype(int)
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        'val_auc': val_auc_curve[best_iter],
        'val_loss': val_loss_curve[best_iter],
        'threshold': threshold,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'epochs': len(val_loss_curve),
        'model': model
    }

def evaluate_tabnet_with_params(X_train, y_train, X_val, y_val, params, threshold, use_gpu, out_prefix):
    """Evaluate TabNet with given parameters."""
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

    # Extract history
    h = tabnet.history
    if isinstance(h, dict):
        h_dict = h
    elif hasattr(h, 'history') and isinstance(h.history, dict):
        h_dict = h.history
    elif hasattr(h, '__dict__') and isinstance(h.__dict__, dict):
        h_dict = h.__dict__
    else:
        raise RuntimeError("TabNet history is not dict-like")

    train_loss = list(h_dict['loss'])
    
    auc_key = None
    for possible_key in ['val_0_auc', 'valid_auc', 'val_auc', 'train_auc']:
        if possible_key in h_dict:
            auc_key = possible_key
            break
    
    if not auc_key:
        raise RuntimeError(f"TabNet history missing AUC key")

    val_auc = list(h_dict[auc_key])
    best_iter = int(np.argmax(val_auc))
    
    # Save model
    save_model_pt(tabnet, f"{out_prefix}_tabnet", model_type="tabnet")
    
    # Save loss curve
    max_len = len(val_auc)
    train_loss_padded = train_loss if len(train_loss) == max_len else \
                       list(train_loss) + [np.nan] * (max_len - len(train_loss))
    
    loss_df = pd.DataFrame({
        'epoch': range(1, len(val_auc) + 1),
        'train_loss': train_loss_padded[:max_len],
        'val_auc': val_auc,
        'val_loss': [1 - auc for auc in val_auc]
    })
    loss_csv = os.path.join(OUTPUT_RESULTS_DIR, f"{os.path.basename(out_prefix)}_tabnet_loss_curve.csv")
    loss_df.to_csv(loss_csv, index=False)
    
    # Save feature importance for TabNet
    try:
        feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
        
        if hasattr(tabnet, 'feature_importances_') and tabnet.feature_importances_ is not None:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': tabnet.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Extract antibiotic, param_source_fold and eval_fold from out_prefix
            # out_prefix format: {label_name}_paramset{source_fold}_evalfold{eval_fold}
            prefix_parts = os.path.basename(out_prefix).split('_')
            antibiotic = '_'.join(prefix_parts[:2])  # e.g., resistance_ciprofloxacin
            param_fold = prefix_parts[2].replace('paramset', '')  # extract param fold number
            eval_fold = prefix_parts[3].replace('evalfold', '')  # extract eval fold number
            importance_csv = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, f"{antibiotic}_paramset{param_fold}_evalfold_{eval_fold}_tabnet_feature_importance.csv")
            importance_df.to_csv(importance_csv, index=False)
    except Exception as e:
        pass
    
    # Calculate metrics with threshold
    proba_val = tabnet.predict_proba(X_val.values)
    y_va_proba = proba_val[:, 1] if proba_val.ndim > 1 and proba_val.shape[1] == 2 else proba_val.ravel()
    y_pred = (y_va_proba >= threshold).astype(int)
    y_val_np = y_val.values if hasattr(y_val, 'values') else y_val
    cm = confusion_matrix(y_val_np, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tp = fn = tn = fp = 0

    return {
        'val_auc': val_auc[best_iter],
        'threshold': threshold,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'epochs': best_iter + 1,
        'model': tabnet
    }

# ============================================================================
# MAIN EVALUATION PIPELINE
# ============================================================================

def run_evaluation_cv():
    """Run evaluation CV using best parameters from grid search."""
    
    print("\n" + "="*80)
    print("EVALUATION CV WITH BEST PARAMETERS")
    print("="*80 + "\n")
    
    # Create output directories
    for d in [OUTPUT_MODELS_DIR, OUTPUT_RESULTS_DIR, OUTPUT_LOSS_DIR, OUTPUT_FEATURE_IMPORTANCE_DIR]:
        os.makedirs(d, exist_ok=True)
    
    # Load training data
    print("[1/4] Loading training data...")
    df_train = pd.read_csv(TRAIN_PATH)
    df_train = filter_by_source(df_train, SOURCE)
    print(f"  ✓ Data shape: {df_train.shape}")
    
    use_gpu = torch.cuda.is_available()
    print(f"  ✓ GPU available: {use_gpu}")
    
    # Storage for all results
    all_evaluation_results = []
    
    # Process each antibiotic
    for label_idx, label_name in enumerate(LABEL_COLS):
        print(f"\n{'='*80}")
        print(f"[{label_idx+2}/4] Processing {label_name}")
        print('='*80)
        
        # Prepare data
        feature_cols = build_base_columns(df_train, label_name)
        df_tr_lab = df_train[df_train[label_name].notna()].copy()
        df_tr_lab = df_tr_lab[df_tr_lab[label_name].isin([0, 1])].copy()
        
        y_all = df_tr_lab[label_name].astype(int)
        feature_cols_for_label = [c for c in feature_cols if c != label_name]
        X_all = df_tr_lab[feature_cols_for_label]
        X_all = X_all.fillna(-1)
        
        print(f"  Dataset: {len(X_all)} samples")
        print(f"  Label distribution: {dict(y_all.value_counts())}")
        
        # Load best parameters from 5 folds
        for model_type in MODEL_TYPES:
            print(f"\n  [{model_type}] Loading parameters from 5 folds...")
            
            param_sets = []
            for fold_num in range(1, 6):
                param_file = os.path.join(INPUT_RESULTS_DIR, 
                                         f"{label_name}_fold{fold_num}_best_params.json")
                
                if os.path.exists(param_file):
                    with open(param_file, 'r') as f:
                        data = json.load(f)
                    
                    if model_type in data and data[model_type]['params']:
                        param_sets.append({
                            'params': data[model_type]['params'],
                            'threshold': data[model_type].get('threshold', 0.5),
                            'source_fold': fold_num
                        })
            
            print(f"    ✓ Loaded {len(param_sets)} parameter sets")
            
            if len(param_sets) == 0:
                print(f"    ✗ No parameters found, skipping {model_type}")
                continue
            
            # Evaluate each parameter set with 5-fold CV
            for param_idx, param_set in enumerate(param_sets):
                source_fold = param_set['source_fold']
                params = param_set['params']
                threshold = param_set['threshold']
                
                print(f"\n    Parameter set {param_idx+1}/5 (from fold {source_fold}):")
                print(f"      Params: {params}")
                print(f"      Threshold: {threshold:.4f}")
                
                # Run 5-fold CV with this parameter set
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                fold_results = []
                
                for eval_fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_all)):
                    eval_fold_num = eval_fold_idx + 1
                    
                    print(f"      Eval fold {eval_fold_num}/5...", end=" ", flush=True)
                    
                    X_tr = X_all.iloc[train_idx]
                    X_val = X_all.iloc[val_idx]
                    y_tr = y_all.iloc[train_idx]
                    y_val = y_all.iloc[val_idx]
                    
                    # Output prefix for this evaluation
                    out_prefix = os.path.join(OUTPUT_MODELS_DIR, 
                                            f"{label_name}_paramset{source_fold}_evalfold{eval_fold_num}")
                    
                    # Evaluate based on model type
                    try:
                        if model_type == "LR":
                            result = evaluate_lr_with_params(X_tr, y_tr, X_val, y_val, 
                                                            params, threshold, out_prefix)
                        elif model_type == "XGBoost":
                            result = evaluate_xgb_with_params(X_tr, y_tr, X_val, y_val, 
                                                             params, threshold, use_gpu, out_prefix)
                        else:  # TabNet
                            result = evaluate_tabnet_with_params(X_tr, y_tr, X_val, y_val, 
                                                                params, threshold, use_gpu, out_prefix)
                        
                        # Calculate sensitivity, specificity, PPV
                        tp, tn, fp, fn = result['tp'], result['tn'], result['fp'], result['fn']
                        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
                        f1 = 2 * (ppv * sensitivity) / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0
                        
                        fold_results.append({
                            'eval_fold': eval_fold_num,
                            'val_loss': result.get('val_loss'),
                            'val_auc': result.get('val_auc'),
                            'sensitivity': sensitivity,
                            'specificity': specificity,
                            'ppv': ppv,
                            'f1': f1
                        })
                        
                        print("✓")
                        
                    except Exception as e:
                        print(f"✗ Error: {str(e)[:50]}")
                        continue
                
                # Calculate mean across 5 evaluation folds
                if fold_results:
                    fold_df = pd.DataFrame(fold_results)
                    mean_results = fold_df.mean()
                    std_results = fold_df.std()
                    
                    print(f"      Mean Val AUC: {mean_results.get('val_auc', 0):.4f} ± {std_results.get('val_auc', 0):.4f}")
                    print(f"      Mean Sensitivity: {mean_results['sensitivity']:.4f} ± {std_results['sensitivity']:.4f}")
                    print(f"      Mean F1: {mean_results['f1']:.4f} ± {std_results['f1']:.4f}")
                    
                    all_evaluation_results.append({
                        'antibiotic': label_name,
                        'model': model_type,
                        'param_source_fold': source_fold,
                        'params': str(params),
                        'threshold': threshold,
                        'mean_val_loss': mean_results.get('val_loss'),
                        'std_val_loss': std_results.get('val_loss'),
                        'mean_val_auc': mean_results.get('val_auc'),
                        'std_val_auc': std_results.get('val_auc'),
                        'mean_sensitivity': mean_results['sensitivity'],
                        'std_sensitivity': std_results['sensitivity'],
                        'mean_specificity': mean_results['specificity'],
                        'std_specificity': std_results['specificity'],
                        'mean_ppv': mean_results['ppv'],
                        'std_ppv': std_results['ppv'],
                        'mean_f1': mean_results['f1'],
                        'std_f1': std_results['f1']
                    })
    
    # Save overall results
    print(f"\n{'='*80}")
    print("[Final] Saving evaluation results...")
    
    if all_evaluation_results:
        results_df = pd.DataFrame(all_evaluation_results)
        results_csv = os.path.join(OUTPUT_RESULTS_DIR, "evaluation_cv_results_all.csv")
        results_df.to_csv(results_csv, index=False)
        print(f"  ✓ Saved: {results_csv}")
        
        # Save best parameters for each antibiotic-model combination
        for label_name in LABEL_COLS:
            for model_type in MODEL_TYPES:
                subset = results_df[
                    (results_df['antibiotic'] == label_name) & 
                    (results_df['model'] == model_type)
                ]
                
                if len(subset) > 0:
                    # Find best by mean_val_auc (or mean_val_loss for LR)
                    if model_type == "LR":
                        best_idx = subset['mean_val_loss'].idxmin()
                    else:
                        best_idx = subset['mean_val_auc'].idxmax()
                    
                    best_row = subset.loc[best_idx]
                    
                    best_params_json = {
                        'antibiotic': label_name,
                        'model': model_type,
                        'params': eval(best_row['params']),
                        'threshold': best_row['threshold'],
                        'param_source_fold': int(best_row['param_source_fold']),
                        'mean_val_loss': float(best_row['mean_val_loss']) if pd.notna(best_row['mean_val_loss']) else None,
                        'std_val_loss': float(best_row['std_val_loss']) if pd.notna(best_row['std_val_loss']) else None,
                        'mean_val_auc': float(best_row['mean_val_auc']) if pd.notna(best_row['mean_val_auc']) else None,
                        'std_val_auc': float(best_row['std_val_auc']) if pd.notna(best_row['std_val_auc']) else None,
                        'mean_sensitivity': float(best_row['mean_sensitivity']),
                        'mean_specificity': float(best_row['mean_specificity']),
                        'mean_ppv': float(best_row['mean_ppv']),
                        'mean_f1': float(best_row['mean_f1'])
                    }
                    
                    # Save to JSON
                    atb_short = label_name.split('_')[1]  # nitrofurantoin or ciprofloxacin
                    best_json_path = os.path.join(OUTPUT_RESULTS_DIR, 
                                                  f"best_params_{atb_short}_{model_type}.json")
                    with open(best_json_path, 'w') as f:
                        json.dump(best_params_json, f, indent=2)
                    print(f"  ✓ Saved best params: {os.path.basename(best_json_path)}")
    
    # Calculate mean and std AUC for each model-antibiotic-parameter combination
    print("\\n[Final] Computing mean AUC ± std for each combination...")
    
    if all_evaluation_results:
        results_df = pd.DataFrame(all_evaluation_results)
        
        # Group by antibiotic, model, and param_source_fold to calculate mean AUC
        auc_summary = results_df.groupby(['antibiotic', 'model', 'param_source_fold']).agg({
            'mean_val_auc': ['mean', 'std'],
            'mean_val_loss': ['mean', 'std'],
            'mean_sensitivity': ['mean', 'std'],
            'mean_specificity': ['mean', 'std'],
            'mean_ppv': ['mean', 'std'],
            'mean_f1': ['mean', 'std']
        }).reset_index()
        
        # Flatten column names
        auc_summary.columns = ['antibiotic', 'model', 'param_source_fold', 
                               'mean_auc', 'std_auc', 'mean_loss', 'std_loss',
                               'mean_sensitivity', 'std_sensitivity',
                               'mean_specificity', 'std_specificity',
                               'mean_ppv', 'std_ppv',
                               'mean_f1', 'std_f1']
        
        # Convert to JSON-friendly format
        auc_dict = {}
        for atb in LABEL_COLS:
            auc_dict[atb] = {}
            subset = auc_summary[auc_summary['antibiotic'] == atb]
            
            for model_type in MODEL_TYPES:
                auc_dict[atb][model_type] = {}
                model_subset = subset[subset['model'] == model_type]
                
                for _, row in model_subset.iterrows():
                    param_fold = int(row['param_source_fold'])
                    auc_dict[atb][model_type][f'param_fold_{param_fold}'] = {
                        'mean_auc': float(row['mean_auc']) if pd.notna(row['mean_auc']) else None,
                        'std_auc': float(row['std_auc']) if pd.notna(row['std_auc']) else None,
                        'mean_loss': float(row['mean_loss']) if pd.notna(row['mean_loss']) else None,
                        'std_loss': float(row['std_loss']) if pd.notna(row['std_loss']) else None,
                        'mean_sensitivity': float(row['mean_sensitivity']),
                        'std_sensitivity': float(row['std_sensitivity']),
                        'mean_specificity': float(row['mean_specificity']),
                        'std_specificity': float(row['std_specificity']),
                        'mean_ppv': float(row['mean_ppv']),
                        'std_ppv': float(row['std_ppv']),
                        'mean_f1': float(row['mean_f1']),
                        'std_f1': float(row['std_f1'])
                    }
        
        # Save to JSON
        auc_json_path = os.path.join(OUTPUT_RESULTS_DIR, "mean_auc_by_model_atb_param.json")
        with open(auc_json_path, 'w') as f:
            json.dump(auc_dict, f, indent=2)
        print(f"  ✓ Saved mean AUC summary: {os.path.basename(auc_json_path)}")
    
    # Aggregate feature importance across all parameter sets and evaluation folds
    print("\\n[Final] Aggregating feature importance...")
    
    for label_name in LABEL_COLS:
        for model_type in MODEL_TYPES:
            model_name_lower = model_type.lower()
            all_importance = []
            
            # Collect all feature importance files for this antibiotic-model combination
            for param_fold in range(1, 6):
                for eval_fold in range(1, 6):
                    importance_file = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, 
                                                   f"{label_name}_paramset{param_fold}_evalfold_{eval_fold}_{model_name_lower}_feature_importance.csv")
                    
                    if os.path.exists(importance_file):
                        try:
                            fold_importance = pd.read_csv(importance_file)
                            fold_importance['label'] = label_name
                            fold_importance['param_fold'] = param_fold
                            fold_importance['eval_fold'] = eval_fold
                            fold_importance['model'] = model_type
                            all_importance.append(fold_importance)
                        except Exception as e:
                            pass
            
            if all_importance:
                # Combine all folds
                combined_importance = pd.concat(all_importance, ignore_index=True)
                
                # Reorder columns
                metadata_cols = ['label', 'model', 'param_fold', 'eval_fold', 'feature']
                importance_cols = [col for col in combined_importance.columns if col not in metadata_cols]
                final_col_order = metadata_cols + importance_cols
                combined_importance = combined_importance[final_col_order]
                
                # Save unified feature importance CSV
                atb_short = label_name.split('_')[1]
                unified_csv = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, 
                                          f"{atb_short}_{model_name_lower}_feature_importance_all.csv")
                combined_importance.to_csv(unified_csv, index=False)
                print(f"  ✓ Saved unified importance: {os.path.basename(unified_csv)}")
                
                # Calculate summary statistics
                if model_type == "LR":
                    summary_cols = ['importance', 'coefficient'] if 'coefficient' in combined_importance.columns else ['importance']
                elif model_type == "XGBoost":
                    available_cols = ['importance_weight', 'importance_gain', 'importance_cover']
                    summary_cols = [col for col in available_cols if col in combined_importance.columns]
                else:  # TabNet
                    summary_cols = ['importance']
                
                if summary_cols:
                    summary_stats = combined_importance.groupby('feature')[summary_cols].agg(['mean', 'std']).round(6)
                    summary_stats.columns = [f'{col[0]}_{col[1]}' for col in summary_stats.columns]
                    summary_stats = summary_stats.reset_index().sort_values(f'{summary_cols[0]}_mean', ascending=False)
                    
                    # Save summary statistics
                    summary_csv = os.path.join(OUTPUT_FEATURE_IMPORTANCE_DIR, 
                                              f"{atb_short}_{model_name_lower}_feature_importance_summary.csv")
                    summary_stats.to_csv(summary_csv, index=False)
                    print(f"  ✓ Saved importance summary: {os.path.basename(summary_csv)}")
    
    print("\n" + "="*80)
    print("EVALUATION CV COMPLETED")
    print("="*80)
    print(f"Results saved to: {OUTPUT_RESULTS_DIR}")
    print(f"Models saved to: {OUTPUT_MODELS_DIR}")
    print(f"Feature importance saved to: {OUTPUT_FEATURE_IMPORTANCE_DIR}")

if __name__ == "__main__":
    run_evaluation_cv()

"""
Test evaluation for trained models from separate dataset training.
Loads models from train_separate_datasets/{dataset_combo}_{atb}/models/ (or an explicitly
provided models directory) and evaluates on the merged test set.
Accepts dataset inputs provided either as comma-separated values ("us,saudi") or underscore
slugs that mirror folder names ("us_saudi").
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (log_loss, roc_auc_score, precision_recall_curve, auc,
                              f1_score, accuracy_score, precision_score, recall_score,
                              confusion_matrix)

# ============================================================================
# COMMAND LINE ARGUMENTS
# ============================================================================
parser = argparse.ArgumentParser(description='Test evaluation for separate dataset trained models')
parser.add_argument('--datasets', type=str, required=True,
                    help="Datasets to test on. Accepts comma-separated values (e.g., 'us,us2') or underscore slugs (e.g., 'us_us2').")
parser.add_argument('--atb', type=str, required=True,
                    help="Antibiotic label name ('resistance_nitrofurantoin' or 'resistance_ciprofloxacin')")
parser.add_argument('--trained_on', type=str, required=True,
                    help="Training source identifier. Accepts either a folder slug (e.g., 'saudi_us2') or an absolute path inside train_separate_datasets (e.g., '/.../saudi_us2_cip/models').")

# ============================================================================
# CONFIG
# ============================================================================

TEST_PATH = "/ibex/project/c2205/xiaoyuan/mimiciv/notes/three_datasets_merged_final_for_test.csv"
BASE_TRAIN_DIR = "/ibex/project/c2205/xiaoyuan/mimiciv/train"

# ============================================================================
# UTILITIES
# ============================================================================

def parse_dataset_input(datasets_str):
    """Parse dataset input supporting comma-separated or underscore-delimited slugs."""
    if not datasets_str:
        raise ValueError("No datasets provided.")

    if ',' in datasets_str:
        datasets = [d.strip() for d in datasets_str.split(',') if d.strip()]
    else:
        datasets = [d.strip() for d in datasets_str.split('_') if d.strip()]

    if not datasets:
        raise ValueError(f"Unable to parse dataset names from '{datasets_str}'.")

    datasets_slug = '_'.join(datasets)
    datasets_display = ','.join(datasets)
    return datasets, datasets_slug, datasets_display


def filter_by_datasets(df, datasets):
    """Filter dataframe by dataset sources."""
    filtered_df = df[df['source'].isin(datasets)].copy()

    print(f"Selected datasets: {datasets}")
    print(f"Filtered data shape: {filtered_df.shape}")
    print("Dataset distribution:")
    for dataset in datasets:
        count = (filtered_df['source'] == dataset).sum()
        print(f"  {dataset}: {count}")

    if len(filtered_df) == 0:
        print(f"Warning: No data found for datasets '{datasets}'!")
        print(f"Available datasets: {df['source'].unique().tolist()}")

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
    
    # Calculate loss
    y_proba_clipped = np.clip(y_pred_proba, 1e-7, 1 - 1e-7)
    metrics['log_loss'] = log_loss(y_true, y_proba_clipped)
    
    return metrics

def load_model(model_path, model_type="default"):
    """Load saved model."""
    try:
        if model_type == "tabnet":
            from pytorch_tabnet.tab_model import TabNetClassifier
            
            # TabNet saves as .zip file
            # model_path might be like: "path/model_best" or "path/model_best.pt"
            # We need to construct the actual .zip path
            base_path = model_path.replace('.pt', '').replace('.zip', '')
            zip_path = base_path + '.zip'
            
            # Check if the .zip file exists
            if not os.path.exists(zip_path):
                print(f"    TabNet model not found: {zip_path}", flush=True)
                return None
            
            print(f"    Loading TabNet from: {zip_path}", flush=True)
            
            # Load the model - TabNet's load_model expects the .zip file path
            loaded_clf = TabNetClassifier()
            loaded_clf.load_model(zip_path)
            return loaded_clf
        else:
            # For LR and XGBoost
            if not os.path.exists(model_path):
                return None
            return torch.load(model_path)
    except Exception as e:
        print(f"    Error loading {model_path}: {str(e)[:80]}", flush=True)
        import traceback
        traceback.print_exc()
        return None
        return None


def extract_tabnet_history_sequences(model):
    """Extract TabNet training curves mirroring train_all logic."""
    history = getattr(model, 'history', None)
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

    if val_auc_full:
        best_iter = int(np.argmax(val_auc_full))
        val_auc_curve = val_auc_full[:best_iter + 1]
        if train_loss_full:
            train_loss_curve = train_loss_full[:len(val_auc_curve)]
        else:
            train_loss_curve = []
    else:
        val_auc_curve = []
        train_loss_curve = train_loss_full

    return val_auc_curve, train_loss_curve


def save_tabnet_curve_csv(curve_dir, trained_on_combo, datasets_slug, atb_short,
                          fold_num, val_auc_curve, train_loss_curve):
    if not val_auc_curve and not train_loss_curve:
        return None

    curve_len = max(len(val_auc_curve), len(train_loss_curve), 1)
    rows = []
    include_train_loss = bool(train_loss_curve)

    for idx in range(curve_len):
        row = {'epoch': idx + 1}
        if include_train_loss:
            if idx < len(train_loss_curve):
                row['train_loss'] = train_loss_curve[idx]
            else:
                row['train_loss'] = train_loss_curve[-1]
        if val_auc_curve:
            if idx < len(val_auc_curve):
                row['val_auc'] = val_auc_curve[idx]
            else:
                row['val_auc'] = val_auc_curve[-1]
            row['val_loss'] = 1 - row['val_auc']
        rows.append(row)

    curve_df = pd.DataFrame(rows)
    filename = f"tabnet_test_curve_{trained_on_combo}_{datasets_slug}_fold{fold_num}_{atb_short}.csv"
    curve_path = os.path.join(curve_dir, filename)
    curve_df.to_csv(curve_path, index=False)
    print(f"    ✓ Saved TabNet test curve: {curve_path}", flush=True)
    return curve_path

# ============================================================================
# MAIN TEST EVALUATION
# ============================================================================

def resolve_training_dirs(trained_on_arg, atb_short):
    """Resolve training directories from slug or explicit path."""
    candidate = trained_on_arg.strip()

    # If user passed a path, respect it directly
    if os.path.sep in candidate:
        base_dir = candidate
        if base_dir.endswith(os.path.sep):
            base_dir = base_dir[:-1]
        if base_dir.endswith('models') and os.path.isdir(base_dir):
            models_dir = base_dir
            base_dir = os.path.dirname(base_dir)
        else:
            models_dir = os.path.join(base_dir, 'models')
        trained_on_combo = os.path.basename(base_dir)
    else:
        trained_on_input = candidate
        if trained_on_input.endswith(('_nit', '_cip')):
            trained_on_folder = trained_on_input
            trained_on_combo = trained_on_input
        else:
            trained_on_combo = f"{trained_on_input}_{atb_short}"
            trained_on_folder = trained_on_combo
        base_dir = os.path.join(BASE_TRAIN_DIR, "train_separate_datasets", trained_on_folder)
        models_dir = os.path.join(base_dir, "models")

    return base_dir, models_dir, trained_on_combo


def run_test_evaluation(datasets_str, atb, trained_on):
    """Test models on specified datasets."""
    
    label_name = atb
    atb_short = 'nit' if 'nitrofurantoin' in label_name else 'cip'
    datasets, datasets_slug, datasets_display = parse_dataset_input(datasets_str)

    MODEL_BASE_DIR, MODELS_DIR, trained_on_combo = resolve_training_dirs(trained_on, atb_short)
    
    print("\n" + "="*80, flush=True)
    print("TEST EVALUATION FOR SEPARATE DATASET MODELS", flush=True)
    print("="*80, flush=True)
    print(f"Test datasets: {datasets_display}", flush=True)
    print(f"Antibiotic: {label_name}", flush=True)
    print(f"Models trained on: {trained_on_combo}", flush=True)
    print(f"Model directory: {MODELS_DIR}", flush=True)
    
    # Set up directories
    OUTPUT_RESULTS_DIR = os.path.join(MODEL_BASE_DIR, "test_results")
    PREDICTIONS_DIR = os.path.join(OUTPUT_RESULTS_DIR, "test_prediction")
    METRICS_DIR = os.path.join(OUTPUT_RESULTS_DIR, "test_metrics")
    CURVE_DIR = os.path.join(OUTPUT_RESULTS_DIR, "test_curve")

    if not os.path.isdir(MODEL_BASE_DIR):
        print(f"ERROR: Training directory not found: {MODEL_BASE_DIR}", flush=True)
        return
    if not os.path.isdir(MODELS_DIR):
        print(f"ERROR: Models directory not found: {MODELS_DIR}", flush=True)
        return

    # Create output directories after verifying model path
    os.makedirs(OUTPUT_RESULTS_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(CURVE_DIR, exist_ok=True)
    
    print(f"Models directory: {MODELS_DIR}", flush=True)
    print(f"Output directory: {OUTPUT_RESULTS_DIR}", flush=True)
    
    # Load test data
    print("\n[1/3] Loading test data...", flush=True)
    df_test = pd.read_csv(TEST_PATH)
    print(f"  ✓ Original test data shape: {df_test.shape}", flush=True)
    
    # Filter by datasets
    df_test = filter_by_datasets(df_test, datasets)
    if len(df_test) == 0:
        print("ERROR: No test data available for specified datasets. Exiting.")
        return
    
    # Filter by label
    df_test = df_test[df_test[label_name].notna()].copy()
    df_test = df_test[df_test[label_name].isin([0, 1])].copy()
    
    feature_cols = build_base_columns(df_test, label_name)
    print(f"  ✓ Loaded {len(feature_cols)} features", flush=True)
    
    df_test[feature_cols] = df_test[feature_cols].fillna(-1)
    
    X_test = df_test[feature_cols]
    y_test = df_test[label_name].astype(int)
    
    print(f"Test set: {len(X_test)} samples", flush=True)
    print(f"Label distribution: {dict(y_test.value_counts())}", flush=True)
    
    use_gpu = torch.cuda.is_available()
    print(f"  ✓ GPU available: {use_gpu}", flush=True)
    if use_gpu:
        print(f"    GPU Name: {torch.cuda.get_device_name(0)}", flush=True)
    
    # Test all 5 folds for all 3 model types
    print(f"\n[2/3] Testing models...", flush=True)
    
    all_results = []
    all_predictions = []
    
    curve_rows = []

    for model_type_name, model_type_short in [("lr", "lr"), ("xgb", "xgb"), ("tabnet", "tabnet")]:
        print(f"\n[{model_type_name.upper()}] Testing models...", flush=True)
        
        fold_results = []
        
        for fold_num in range(1, 6):
            fold_tag = f"{label_name}_fold{fold_num}"
            
            # Construct model path
            if model_type_short == "tabnet":
                # TabNet models are saved as .zip, but we pass base path without extension
                model_path = os.path.join(MODELS_DIR, f"{fold_tag}_{model_type_short}_best")
            else:
                model_path = os.path.join(MODELS_DIR, f"{fold_tag}_{model_type_short}_best.pt")
            
            print(f"\n  Fold {fold_num}/5:", flush=True)
            if model_type_short == "tabnet":
                print(f"    Model path (base): {model_path}", flush=True)
                print(f"    Expected .zip file: {model_path}.zip", flush=True)
            else:
                print(f"    Model path: {model_path}", flush=True)
            
            # Load model
            model = load_model(model_path, model_type=model_type_short)
            if model is None:
                print(f"    ✗ Model not found, skipping", flush=True)
                continue
            
            try:
                # Make predictions
                if model_type_short == "lr":
                    lr, scaler = model
                    X_test_scaled = scaler.transform(X_test)
                    y_pred_proba = lr.predict_proba(X_test_scaled)[:, 1]
                elif model_type_short == "xgb":
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                else:  # tabnet
                    proba = model.predict_proba(X_test.values)
                    y_pred_proba = proba[:, 1] if proba.ndim > 1 and proba.shape[1] == 2 else proba.ravel()
                    tabnet_val_curve, tabnet_train_curve = extract_tabnet_history_sequences(model)
                    save_tabnet_curve_csv(CURVE_DIR, trained_on_combo, datasets_slug,
                                          atb_short, fold_num, tabnet_val_curve, tabnet_train_curve)

                if model_type_short != "tabnet":
                    tabnet_val_curve, tabnet_train_curve = [], []
                
                # Load best threshold from training
                training_results_dir = os.path.join(MODEL_BASE_DIR, "results")
                metrics_file = os.path.join(training_results_dir, f"{label_name}_evaluation_metrics_{model_type_short}.csv")
                
                threshold = 0.5  # default
                if os.path.exists(metrics_file):
                    metrics_df = pd.read_csv(metrics_file)
                    fold_row = metrics_df[metrics_df['fold'] == fold_num]
                    if len(fold_row) > 0:
                        threshold = fold_row.iloc[0]['threshold']
                        print(f"    Using training threshold: {threshold:.3f}", flush=True)
                
                # Calculate metrics
                metrics = calculate_metrics(y_test.values, y_pred_proba, threshold)
                
                print(f"    ✓ Test AUROC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}, Loss={metrics['log_loss']:.4f}", flush=True)
                
                # Store results
                result = {
                    'trained_on': trained_on_combo,
                    'test_datasets': datasets_display,
                    'antibiotic': label_name,
                    'fold': fold_num,
                    'model': model_type_name.upper(),
                    'threshold': metrics['threshold'],
                    'test_roc_auc': metrics['roc_auc'],
                    'test_auprc': metrics['auprc'],
                    'test_accuracy': metrics['accuracy'],
                    'test_precision': metrics['precision'],
                    'test_recall': metrics['recall'],
                    'test_f1': metrics['f1'],
                    'test_sensitivity': metrics['sensitivity'],
                    'test_specificity': metrics['specificity'],
                    'test_ppv': metrics['ppv'],
                    'test_npv': metrics['npv'],
                    'test_tp': metrics['tp'],
                    'test_tn': metrics['tn'],
                    'test_fp': metrics['fp'],
                    'test_fn': metrics['fn'],
                    'test_log_loss': metrics['log_loss']
                }
                all_results.append(result)
                fold_results.append(metrics)
                curve_rows.append({
                    'trained_on': trained_on_combo,
                    'test_datasets': datasets_display,
                    'antibiotic': label_name,
                    'fold': fold_num,
                    'model': model_type_name.upper(),
                    'test_roc_auc': metrics['roc_auc'],
                    'test_log_loss': metrics['log_loss']
                })
                
                # Store predictions
                for i in range(len(y_test)):
                    all_predictions.append({
                        'trained_on': trained_on_combo,
                        'test_datasets': datasets_display,
                        'antibiotic': label_name,
                        'fold': fold_num,
                        'model': model_type_name.upper(),
                        'sample_index': y_test.index[i],
                        'true_label': y_test.iloc[i],
                        'predicted_probability': y_pred_proba[i],
                        'predicted_label': (y_pred_proba[i] >= threshold).astype(int),
                        'threshold': threshold
                    })
                
            except Exception as e:
                print(f"    ✗ Prediction error: {str(e)[:80]}", flush=True)
                import traceback
                traceback.print_exc()
                continue
        
        # Compute aggregate statistics for this model type
        if fold_results:
            print(f"\n  [{model_type_name.upper()}] Aggregate across 5 folds:", flush=True)
            metric_keys = ['roc_auc', 'auprc', 'accuracy', 'precision', 'recall', 'f1',
                          'sensitivity', 'specificity', 'ppv', 'npv', 'log_loss']
            
            for metric_key in metric_keys:
                values = [r[metric_key] for r in fold_results]
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"    {metric_key}: {mean_val:.4f} ± {std_val:.4f}", flush=True)
            
            # Add aggregate row
            agg_result = {
                'trained_on': trained_on_combo,
                'test_datasets': datasets_display,
                'antibiotic': label_name,
                'fold': 'MEAN',
                'model': model_type_name.upper(),
                'threshold': np.mean([r['threshold'] for r in fold_results])
            }
            for metric_key in metric_keys:
                values = [r[metric_key] for r in fold_results]
                agg_result[f'test_{metric_key}'] = np.mean(values)
            agg_result.update({'test_tp': '-', 'test_tn': '-', 'test_fp': '-', 'test_fn': '-'})
            all_results.append(agg_result)
            
            # Add STD row
            std_result = {
                'trained_on': trained_on_combo,
                'test_datasets': datasets_display,
                'antibiotic': label_name,
                'fold': 'STD',
                'model': model_type_name.upper(),
                'threshold': np.std([r['threshold'] for r in fold_results])
            }
            for metric_key in metric_keys:
                values = [r[metric_key] for r in fold_results]
                std_result[f'test_{metric_key}'] = np.std(values)
            std_result.update({'test_tp': '-', 'test_tn': '-', 'test_fp': '-', 'test_fn': '-'})
            all_results.append(std_result)

            curve_rows.append({
                'trained_on': trained_on_combo,
                'test_datasets': datasets_display,
                'antibiotic': label_name,
                'fold': 'MEAN',
                'model': model_type_name.upper(),
                'test_roc_auc': agg_result.get('test_roc_auc'),
                'test_log_loss': agg_result.get('test_log_loss')
            })
            curve_rows.append({
                'trained_on': trained_on_combo,
                'test_datasets': datasets_display,
                'antibiotic': label_name,
                'fold': 'STD',
                'model': model_type_name.upper(),
                'test_roc_auc': std_result.get('test_roc_auc'),
                'test_log_loss': std_result.get('test_log_loss')
            })
    
    # Save results
    print(f"\n[3/3] Saving results...", flush=True)
    
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_csv = os.path.join(METRICS_DIR, f"test_metrics_{datasets_slug}_{atb_short}.csv")
        results_df.to_csv(results_csv, index=False)
        print(f"  ✓ Saved test metrics: {results_csv}", flush=True)
    
    if all_predictions:
        predictions_df = pd.DataFrame(all_predictions)
        predictions_csv = os.path.join(PREDICTIONS_DIR, f"test_prediction_{datasets_slug}_{atb_short}.csv")
        predictions_df.to_csv(predictions_csv, index=False)
        print(f"  ✓ Saved test predictions: {predictions_csv}", flush=True)

    if curve_rows:
        curves_df = pd.DataFrame(curve_rows)
        curve_csv = os.path.join(CURVE_DIR, f"test_curve_{datasets_slug}_{atb_short}.csv")
        curves_df.to_csv(curve_csv, index=False)
        print(f"  ✓ Saved test curve (AUROC & loss): {curve_csv}", flush=True)
    
    print("\n" + "="*80, flush=True)
    print("TEST EVALUATION COMPLETED SUCCESSFULLY", flush=True)
    print("="*80 + "\n", flush=True)
    print(f"Results saved to: {OUTPUT_RESULTS_DIR}", flush=True)

if __name__ == "__main__":
    args = parser.parse_args()
    run_test_evaluation(datasets_str=args.datasets, atb=args.atb, trained_on=args.trained_on)

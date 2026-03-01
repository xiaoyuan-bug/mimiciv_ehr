# MIMIC-IV AMR Pipeline (GitHub Bundle)

This folder is a reorganized, GitHub-ready package of the code and SLURM scripts from:
`/ibex/project/c2205/xiaoyuan/mimiciv`

It documents the full workflow:

1. Data processing
2. Train/test split
3. Model training
4. Testing and evaluation

---

## 1) Data processing 

### 2.1 Antibiotic exposure feature processing

- `src/data_processing/classify_antibiotics.py`
  - classifies prescription drug names into antibiotic exposure classes using regex patterns.
- `src/data_processing/antibiotic_patterns_refined.py`
- `src/data_processing/antibiotic_patterns_updated.py`
  - maintain/refine exposure matching patterns.

### 2.2 Text feature processing

- `src/text_features/note_embedding.py`, `src/text_features/note_embedding_sample.py`
  - generate note embeddings.
- `src/text_features/NER_*.py`
  - extract entity-level textual features.
- `src/text_features/pca_on_note_embedding.py`
  - reduces note embedding from 128D to 20D (Incremental PCA), writes reduced features and saves PCA model.

### 2.3 Tabular processing and merging

- src/data_processing

  - feature encoding/preprocessing.
- src `/data_merge.ipynb`

  - merges microbiology, demographics, admission, and prescription related tables.

---

## 2) Dataset split 

Main notebook:

- `notebooks/datacheck.ipynb`

Key logic implemented there:

1. append/align columns across datasets (including note/entity embedding columns and mapped names)
2. generate complete merged file:
   - `three_datasets_merged_final_for_complete.csv`
3. split into train/test using `is_train` column:
   - train: rows with `is_train == 1` → `three_datasets_merged_final_for_train.csv`
   - test: rows with `is_train == 0` → `three_datasets_merged_final_for_test.csv`

Referenced paths are listed in:

- `configs/data_paths_manifest.txt`

---

## 3) Model training

Main training entry points:

- `src/training/grid_search_cv.py`
  - parameters grid search
- `src/training/train_all.py`
  - train on selected combined sources
- `src/training/train_separate_datasets_cv.py`
  - per dataset training

Typical setup in training scripts:

- input train set: `three_datasets_merged_final_for_train.csv`
- labels: `resistance_nitrofurantoin`, `resistance_ciprofloxacin`
- models: Logistic Regression, XGBoost, TabNet
- CV: 5 folds
- threshold optimization: based on validation performance
- outputs: models, loss curves, feature importance, metrics JSON/CSV

SLURM launchers:

- `slurm/run_cv_grid_search.sh`
- `slurm/run_train_all.sh`
- `slurm/run_train_separate_cv.sh`

---

## 4) Testing and evaluation

Testing scripts:

- `src/training/test_models_us_saudi_us2.py`
- `src/training/test_separate_datasets_models.py`

SLURM launchers:

- `slurm/run_test_us_saudi_us2.sh`
- `slurm/run_test_separate_datasets.sh`
- `slurm/run_evaluate_cv.sh`

---

# Photometric Classification of Celestial Objects (SDSS17)

A comparative machine learning study classifying **100,000 Sloan Digital Sky Survey (SDSS DR17)** observations into **Galaxies**, **Stars**, and **Quasars (QSO)** using photometric filter magnitudes, redshift, and engineered astrophysical color indices.

**Authors:** Miftahul Islam Prangon, Ahetasham Shifat, and Md Al Shahriar Abid  
**Affiliation:** Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh  
**Report:** [Photometric_Classification_of_Celestial_Objects_SDSS17.pdf](docs/Photometric_Classification_of_Celestial_Objects_SDSS17.pdf)

---

## Key Results

Evaluated on a stratified 80/20 split (`80,000` training / `20,000` testing samples) across 10 physical features (`u`, `g`, `r`, `i`, `z`, `redshift`, and color indices `u-g`, `g-r`, `r-i`, `i-z`):

| Model | Configuration | Test Accuracy |
| :--- | :--- | :---: |
| **Random Forest** | `n_estimators=100` | **98.00%** |
| **XGBoost** | `n_estimators=100`, `lr=0.1`, `max_depth=5` | 97.69% |
| **Multilayer Perceptron (Deep)** | `hidden_layer_sizes=(32, 32, 32)`, `StandardScaler` | 97.43% |
| **Multilayer Perceptron (Wide)** | `hidden_layer_sizes=(128,)`, `StandardScaler` | 97.42% |
| **Decision Tree (Baseline)** | `max_depth=3` | 95.66% |

- **Class separability:** On the Random Forest classifier, One-vs-Rest ROC-AUC scores exceed `0.99` across all three celestial classes (`0.9999`, `0.9952`, and `0.9926`).
- **Feature engineering impact:** Adjacent color indices (`r-i`, `u-g`, `g-r`, `i-z`) exhibit stronger linear and non-linear discriminability than raw magnitudes alone, with `redshift` and `r-i` ranking highest across both Gini and Gain importance metrics.

<p align="center">
  <img src="reports/figures/model_accuracy_comparison.png" alt="Model accuracy comparison on SDSS17" width="80%">
</p>

<p align="center">
  <img src="reports/figures/feature_importance_comparison.png" alt="Random Forest vs XGBoost feature importance" width="85%">
</p>

---

## Dataset & Preprocessing Pipeline

- **Source:** [SDSS17 Stellar Classification Dataset](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) (`100,000` observations: `59,445` Galaxies, `21,594` Stars, `18,961` Quasars; zero missing values).
- **Leakage Prevention:** Drops survey and telescope metadata (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID`) and sky coordinates (`alpha`, `delta`) so models learn strictly from intrinsic photometric measurements and redshift.
- **Astrophysical Feature Engineering:** Computes spectral-slope color indices (`u_g`, `g_r`, `r_i`, `i_z`) from the five SDSS passbands.
- **Standardization:** Applies `StandardScaler` fitted strictly on the training split prior to training the MLP architectures.

<p align="center">
  <img src="reports/figures/engineered_correlation_heatmap.png" alt="Correlation heatmap of photometric features and color indices" width="80%">
</p>

---

## Repository Structure

```text
stellar-photometric-classification/
├── docs/
│   └── Photometric_Classification_of_Celestial_Objects_SDSS17.pdf
├── notebooks/
│   └── sdss17_celestial_classification.ipynb
├── reports/
│   └── figures/
│       ├── decision_tree_structure.png
│       ├── engineered_correlation_heatmap.png
│       ├── feature_importance_comparison.png
│       ├── model_accuracy_comparison.png
│       ├── raw_correlation_heatmap.png
│       ├── rf_feature_importance.png
│       └── xgb_feature_importance.png
├── src/
│   ├── config.py          # Feature lists, leakage columns, and split configuration
│   ├── features.py        # Color-index engineering and leakage column filtering
│   └── models.py          # Decision Tree, Random Forest, XGBoost, and MLP builders
├── tests/
│   └── test_features_and_models.py
├── requirements.txt
└── README.md
```

---

## Reproducibility

Run unit tests locally (standard library only):

```bash
python3 -m unittest discover -s tests -v
```

To run the full SDSS17 training notebook:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/sdss17_celestial_classification.ipynb
```

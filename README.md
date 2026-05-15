# Bird Strike Damage Prediction

A machine learning classification project that predicts whether an aircraft sustains damage from a bird strike, using the FAA Wildlife Strike Database. Built as a course project, the work walks through three successive models — Random Forest, Logistic Regression, and Histogram-Based Gradient Boosting — with each iteration motivated by what the previous one revealed about the data.

## Problem

Given features describing a bird strike incident (species, aircraft type, phase of flight, altitude, speed, weather, etc.), predict the binary target `INDICATED_DAMAGE` (1 = damage, 0 = no damage). The dataset is heavily class-imbalanced, so **balanced accuracy** is used as the primary evaluation metric.

## Data

- **Source:** FAA Wildlife Strike Database (`train.csv` / `test.csv`)
- **Target:** `INDICATED_DAMAGE`
- Substantial missingness across several informative columns (speed, height, distance) and a number of high-cardinality categorical fields (species, airport, aircraft, operator).

## Approach

The notebook is structured as a progression of three models, each addressing the weaknesses of the previous one.

### 1. Random Forest (baseline)
Chosen first because it tolerates mixed feature types, handles missing data reasonably, and requires no normalization. Minimal feature engineering: ordinal mappings for `SIZE` and `NUM_STRUCK`, missingness flags for high-missing numerics, and a few derived binary flags (`ON_GROUND`, `MULTIPLE_STRIKE`, `IS_HIGH_RISK_PHASE`). Hyperparameters tuned by hand.

**Validation balanced accuracy: ~0.72**

### 2. Logistic Regression
A simpler model, but paired with more aggressive feature engineering and target encoding for high-cardinality categoricals (`SPECIES_ID`, `AIRPORT_ID`, `AIRCRAFT`, `OPID`). Used 5-fold cross-validation with out-of-fold predictions to tune the decision threshold rather than relying on `class_weight="balanced"`, keeping the predicted probabilities better calibrated.

**CV balanced accuracy: ~0.80**

### 3. Histogram-Based Gradient Boosting (final model)
The final model combines what worked in the previous two. Additional feature engineering:
- Physics-based interactions: `SPEED²`, `ENERGY_SIZE = SPEED² × SIZE`, `MOMENTUM_PROXY = AC_MASS × SPEED`
- Cyclical encoding for `INCIDENT_MONTH` (sin/cos) to capture seasonality
- Binned altitude into a `HEIGHT_BUCKET` ordinal
- Expanded target-encoded columns to include aircraft/engine make and model codes (`AMA`, `AMO`, `EMA`, `EMO`)

Same 5-fold CV + threshold-tuning protocol as the logistic regression. An attempted ensemble of HGBT + Logistic Regression slightly degraded performance, so the standalone HGBT was kept as the final model.

**This was the best-performing model.**
**Achieved ~0.82 balanced accuracy.**

## Key techniques

- Target encoding with internal CV (via `sklearn.preprocessing.TargetEncoder`) to avoid target leakage on high-cardinality categoricals
- Frequency encoding as a fallback for non-target-encoded high-cardinality columns
- Missingness indicators as separate features
- Out-of-fold probability stacking for threshold selection
- Stateless feature engineering kept separate from the fitted preprocessor to prevent train/test leakage

## Repository structure

```
.
├── bird_strike_damage_prediction.ipynb   # Full pipeline: EDA, three models, evaluation
└── README.md
```

The notebook is self-contained and runs top-to-bottom, given `train.csv` and `test.csv` in the expected directory.

## Requirements

- Python 3.10+
- `numpy`, `pandas`, `matplotlib`
- `scikit-learn` (≥1.3 for `TargetEncoder`)

## Things I tried that didn't move the needle

- **CatBoost / native categorical gradient boosting:** tried as an alternative to the manual target-encoding + HGBT pipeline, hoping native categorical handling would capture interactions better. Performance was roughly comparable to the final HGBT model, not meaningfully better, so I stuck with HGBT for simplicity.
- **HGBT + Logistic Regression ensemble:** slightly degraded balanced accuracy versus HGBT alone, so it was dropped.

# CSIS 4260 Final Project 2 Christina Francke, Ibrahim Hanif, Anmol Kaur
# OR Delay Predictor & Streamlit Dashboard

A two-stage machine learning system and interactive Streamlit dashboard for predicting post-operative discharge delays and expected delay durations from pre-procedure scheduling and pre-operative length-of-stay (Preop LOS).

##  Overview
**Delay Event Classifier** (`event_model.pkl`): A RandomForestClassifier inside a pipeline that predicts probability distributions across delay causes (Bed Not Available, Housekeeping, Nurse Not Ready, Transport) and No Delay.

**Delay Duration Regressor** (`duration_models.pkl`): Per-event RandomForestRegressor pipelines trained on historical cases with recorded delay durations to estimate expected delay minutes for each non-zero delay category.

**Streamlit Dashboard**: An interactive web interface displaying similar historical cases, predicted event probabilities, estimated delay durations, and historical event distributions.

**Input & Derived Features**
The models use 5 raw inputs from the dashboard sidebar plus 2 derived bucket features to form 7 model features:

---
## Input & Derived Features

### Raw Sidebar Inputs

**Procedure Code**: Categorical procedure identifier from model_data.csv.

**Procedure Location**: Categorical OR/procedure location filtered to match the selected Procedure Code when available.

**Scheduled Weekday**: Day of the week (Monday through Sunday).

**Scheduled Start Time**: Time entry for scheduled start time in 24 hour format (00:00–23:00).

**Current Preop LOS (minutes)**: Numeric slider (0–500 minutes).

### Derived Features
**Time Block**: Sourced from Scheduled Hour. Rules - Night (0–6), Morning (6–12), Afternoon (12–17), Evening (17–24)

**Preop LOS Group**: Sourced from Preop LOS. Rules - 0-30, 31-60, 61-120, 121-240, 240+ (include_lowest=True)

---
## Preprocessing & Modeling Architecture
Both the classifier and duration regressors wrap preprocessing and modeling in a scikit-learn pipeline so raw input schemas remain consistent between training and inference:

**1. Categorical Features** (Procedure Code, Procedure Location, Scheduled Weekday, Time Block, Preop LOS Group):

- Preserves NaN prior to imputation so missing entries map cleanly to "Unknown" via SimpleImputer(strategy="constant", fill_value="Unknown").

- Encoded with OneHotEncoder(handle_unknown="ignore").

**2. Numeric Features** (Scheduled Hour, Preop LOS):

- Missing/non-numeric entries coerced to NaN and imputed with -1 via SimpleImputer(strategy="constant", fill_value=-1).

**Estimators**:

**Classifier**: RandomForestClassifier(n_estimators=500, max_depth=15, min_samples_leaf=5, class_weight="balanced", random_state=42)

**Duration Regressors**: RandomForestRegressor(n_estimators=500, random_state=42) per delay event.

---
## Dashboard Sections & Calculations

**Historical Reference**: Shows count of historical rows matching Procedure Code and Procedure Location, alongside the selected Current Preop LOS.

**Predicted Event Probabilities**: Ranks all model classes (event_model.classes_) by predicted probability (%) and renders a table and bar chart.

**Predicted Delay Durations**: For each non-No Delay event present in duration_models, displays event probability (%) and predicted duration (min).

**Expected Delay (Weighted)**:
$$\text{Expected Delay} = \sum_{i} p_i \cdot d_i$$

where $p_i$ is the predicted probability (as a decimal) and $d_i$ is the predicted duration in minutes for delay event $i$.

**Historical Distribution For Similar Cases**: Displays historical delay event percentages and up to the last 20 matching cases from model_data.csv.


---
## Project Files
- **02_load_and_clean.py** — Join and clean historical OR scheduling, Preop LOS, and delay event/duration datasets.

- **model_data.csv** - Cleaned historical OR scheduling, Preop LOS, and delay event/duration dataset.

- **Model1.0.py** — Engineering features, model training, evaluation (accuracy_score, classification_report, mean_absolute_error), and model export via joblib.dump().

- **Dashboard1.0.py** — Streamlit application loading model_data.csv, event_model.pkl, and duration_models.pkl.

- **event_model.pkl** — Serialized classification pipeline.

- **duration_models.pkl** — Serialized dictionary mapping delay event names to trained regression pipeline objects.

---

## 📦 Installation & Setup

# Download Folder
```Bash
cd CSIS_4260_FinalProject_ChristinaFrancke
```

# Create and activate a virtual environment:
```Bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

# Install dependencies:
```Bash
pip install -r requirements.txt
```

---

## 🚀 Usage

1.  **Create model_data using 02_load_and_clean.py**

```Bash
python 01_load_and_clean.py
```

2. **Build Classification and Regression Pipelines**

```Bash
python Model1.0.py
```

3. **Execute Streamlit OR Discharge Delay Predictor Dashboard**

```Bash
streamlit run Dashboard1.0.py
```
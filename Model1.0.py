import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Load data
df = pd.read_csv("model_data.csv")
print("Raw shape:", df.shape)

# 2. Clean and engineer features
df["Preop LOS"] = pd.to_numeric(df["Preop LOS"], errors="coerce")

df["Scheduled Start Time"] = pd.to_datetime(
    df["Scheduled Start Time"], format="%H:%M", errors="coerce"
)
df["Scheduled Hour"] = df["Scheduled Start Time"].dt.hour.astype(float)

df["Time Block"] = pd.cut(
    df["Scheduled Hour"],
    bins=[0, 6, 12, 17, 24],
    labels=["Night", "Morning", "Afternoon", "Evening"],
    include_lowest=True,
)

df["Preop LOS Group"] = pd.cut(
    df["Preop LOS"],
    bins=[0, 30, 60, 120, 240, 9999],
    labels=["0-30", "31-60", "61-120", "121-240", "240+"],
    include_lowest=True,
)

# 3. Create Event and Duration targets consistently
event_cols_map = [
    ("Event A-Bed Not Avail", "Bed Not Available"),
    ("Event B-Housekeeping", "Housekeeping"),
    ("Event C-Nurse not Ready", "Nurse Not Ready"),
    ("Event D-Transport", "Transport"),
]

event_conditions = [df[col].notna() for col, _ in event_cols_map]
event_choices = [label for _, label in event_cols_map]
df["Event"] = np.select(event_conditions, event_choices, default="No Delay")

# Match the first matching delay event so Event and Duration stay aligned
df["Duration"] = np.nan
for col, label in event_cols_map:
  mask = (df["Event"] == label) & df[col].notna()
  df.loc[mask, "Duration"] = pd.to_numeric(df.loc[mask, col], errors="coerce")

print("\nEvent counts:\n", df["Event"].value_counts())

# 4. Define features and preserve real missing values before imputation
categorical_cols = [
    "Procedure Code",
    "Procedure Location",
    "Scheduled Weekday",
    "Time Block",
    "Preop LOS Group",
]
numeric_cols = [
    "Scheduled Hour",
    "Preop LOS",
]
features = categorical_cols + numeric_cols

for col in categorical_cols:
  # Convert non-null values to str while keeping NaN as NaN for SimpleImputer
  df[col] = df[col].where(df[col].isna(), df[col].astype(str))

for col in numeric_cols:
  df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)


def make_preprocessor():
  return ColumnTransformer(
      transformers=[
          (
              "cat",
              Pipeline([
                  (
                      "imputer",
                      SimpleImputer(strategy="constant", fill_value="Unknown"),
                  ),
                  ("onehot", OneHotEncoder(handle_unknown="ignore")),
              ]),
              categorical_cols,
          ),
          (
              "num",
              Pipeline(
                  [("imputer", SimpleImputer(strategy="constant", fill_value=-1))]
              ),
              numeric_cols,
          ),
      ]
  )


# 5. Train classification model
X = df[features]
y = df["Event"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

event_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    (
        "rf",
        RandomForestClassifier(
            n_estimators=500,
            max_depth=15,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    ),
])

event_model.fit(X_train, y_train)
pred = event_model.predict(X_test)

print("\nClassifier Performance:")
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))

# 6. Train duration regression models per delay event
duration_df = df[(df["Event"] != "No Delay") & (df["Duration"].notna())].copy()
duration_models = {}

print("\nRegression Model Performance:")
for event_name in duration_df["Event"].unique():
  subset = duration_df[duration_df["Event"] == event_name]
  if len(subset) < 20:
    continue

  X_dur = subset[features]
  y_dur = subset["Duration"]

  X_train_dur, X_test_dur, y_train_dur, y_test_dur = train_test_split(
      X_dur, y_dur, test_size=0.20, random_state=42
  )

  model = Pipeline([
      ("preprocessor", make_preprocessor()),
      (
          "rf",
          RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1),
      ),
  ])

  model.fit(X_train_dur, y_train_dur)
  pred_dur = model.predict(X_test_dur)
  mae = mean_absolute_error(y_test_dur, pred_dur)

  print(f"{event_name} MAE: {mae:.2f} min")
  duration_models[event_name] = model

# 7. Save trained models
joblib.dump(event_model, "event_model.pkl")
joblib.dump(duration_models, "duration_models.pkl")
print("\nSaved updated models successfully!")
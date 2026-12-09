import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(page_title="OR Delay Predictor", layout="wide")

st.title("🏥 OR Discharge Delay Predictor")

st.markdown("""
Predict likely OR delay events and duration using:
- Procedure Code
- Procedure Location
- Scheduled Weekday
- Scheduled Start Time
- Current Preop LOS
""")


# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
  return pd.read_csv("model_data.csv")


history = load_data()


# =====================================================
# LOAD MODELS
# =====================================================
@st.cache_resource
def load_models():
  event_model = joblib.load("event_model.pkl")
  duration_models = joblib.load("duration_models.pkl")
  return event_model, duration_models


event_model, duration_models = load_models()


def get_expected_raw_cols(model, fallback_cols):
  if hasattr(model, "feature_names_in_"):
    return list(model.feature_names_in_)
  if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
    prep = model.named_steps["preprocessor"]
    if hasattr(prep, "feature_names_in_"):
      return list(prep.feature_names_in_)
  return fallback_cols


# =====================================================
# SIDEBAR INPUTS
# =====================================================
st.sidebar.header("Prediction Inputs")

procedure_codes = sorted(
    history["Procedure Code"].dropna().astype(str).unique()
)
procedure_code = st.sidebar.selectbox("Procedure Code", procedure_codes)

available_locations = sorted(
    history.loc[
        history["Procedure Code"].astype(str) == procedure_code,
        "Procedure Location",
    ]
    .dropna()
    .astype(str)
    .unique()
)
if len(available_locations) == 0:
  available_locations = sorted(
      history["Procedure Location"].dropna().astype(str).unique()
  )

procedure_location = st.sidebar.selectbox(
    "Procedure Location", available_locations
)

weekday = st.sidebar.selectbox(
    "Scheduled Weekday",
    [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ],
)

scheduled_time = st.sidebar.time_input("Scheduled Start Time")
hour = scheduled_time.hour

preop_los = st.sidebar.slider(
    "Current Preop LOS (minutes)",
    min_value=0,
    max_value=500,
    value=30,
    step=1,
)

# =====================================================
# DERIVED FEATURES
# =====================================================
if hour < 6:
  time_block = "Night"
elif hour < 12:
  time_block = "Morning"
elif hour < 17:
  time_block = "Afternoon"
else:
  time_block = "Evening"

if preop_los <= 30:
  los_group = "0-30"
elif preop_los <= 60:
  los_group = "31-60"
elif preop_los <= 120:
  los_group = "61-120"
elif preop_los <= 240:
  los_group = "121-240"
else:
  los_group = "240+"

# =====================================================
# BUILD PREDICTION CASE
# =====================================================
raw_feature_cols = [
    "Procedure Code",
    "Procedure Location",
    "Scheduled Weekday",
    "Scheduled Hour",
    "Time Block",
    "Preop LOS",
    "Preop LOS Group",
]

future_case = pd.DataFrame([{
    "Procedure Code": str(procedure_code),
    "Procedure Location": str(procedure_location),
    "Scheduled Weekday": str(weekday),
    "Scheduled Hour": float(hour),
    "Time Block": str(time_block),
    "Preop LOS": float(preop_los),
    "Preop LOS Group": str(los_group),
}])

expected_cols = get_expected_raw_cols(event_model, raw_feature_cols)
for col in expected_cols:
  if col not in future_case.columns:
    future_case[col] = np.nan
future_case = future_case[expected_cols]

# =====================================================
# HISTORICAL REFERENCE
# =====================================================
similar_cases = history[
    (history["Procedure Code"].astype(str) == procedure_code)
    & (history["Procedure Location"].astype(str) == procedure_location)
]

st.subheader("Historical Reference")
col1, col2 = st.columns(2)
with col1:
  st.metric("Similar Historical Cases", len(similar_cases))
with col2:
  st.metric("Current Preop LOS", preop_los)

# =====================================================
# PREDICTION BUTTON
# =====================================================
predict = st.button("Predict Delay")

if predict:
  # Pass raw future_case directly into the fitted Pipeline
  probabilities = event_model.predict_proba(future_case)[0]
  results = pd.DataFrame(
      {"Event": event_model.classes_, "Probability": probabilities}
  ).sort_values("Probability", ascending=False)

  st.subheader("Predicted Event Probabilities")
  display_results = results.copy()
  display_results["Probability"] = (display_results["Probability"] * 100).round(
      1
  )
  st.dataframe(display_results, use_container_width=True)
  st.bar_chart(results.set_index("Event"))

  # =================================================
  # DURATION ESTIMATES
  # =================================================
  duration_rows = []
  for event_name in results["Event"]:
    if event_name == "No Delay":
      continue
    if event_name not in duration_models:
      continue

    dur_model = duration_models[event_name]
    dur_cols = get_expected_raw_cols(dur_model, expected_cols)
    dur_input = future_case.reindex(columns=dur_cols)

    duration = dur_model.predict(dur_input)[0]
    probability = results.loc[results["Event"] == event_name, "Probability"].iloc[
        0
    ]

    duration_rows.append(
        [event_name, round(probability * 100, 1), round(duration, 1)]
    )

  duration_df = pd.DataFrame(
      duration_rows,
      columns=["Event", "Probability %", "Predicted Duration (min)"],
  )

  st.subheader("Predicted Delay Durations")
  st.dataframe(duration_df, use_container_width=True)

  weighted_delay = (
      duration_df["Probability %"] / 100 * duration_df["Predicted Duration (min)"]
  ).sum()
  st.metric("Expected Delay", f"{weighted_delay:.1f} minutes")

  most_likely = results.iloc[0]
  st.success(
      f"Most Likely Outcome: {most_likely['Event']}\n\nProbability:"
      f" {most_likely['Probability']:.1%}"
  )

# =====================================================
# HISTORICAL EVENT DISTRIBUTION
# =====================================================
st.subheader("Historical Distribution For Similar Cases")
if len(similar_cases) > 0:
  event_conditions = [
      similar_cases["Event A-Bed Not Avail"].notna(),
      similar_cases["Event B-Housekeeping"].notna(),
      similar_cases["Event C-Nurse not Ready"].notna(),
      similar_cases["Event D-Transport"].notna(),
  ]
  event_choices = [
      "Bed Not Available",
      "Housekeeping",
      "Nurse Not Ready",
      "Transport",
  ]

  similar_cases = similar_cases.copy()
  similar_cases["Event"] = np.select(
      event_conditions, event_choices, default="No Delay"
  )
  distribution = (
      similar_cases["Event"].value_counts(normalize=True) * 100
  ).round(1)

  st.bar_chart(distribution)
  st.subheader("Recent Similar Cases")
  display_columns = [
      "Visit Number",
      "Scheduled Weekday",
      "Procedure Code",
      "Procedure Location",
      "Preop LOS",
      "Event",
  ]
  available_columns = [
      col for col in display_columns if col in similar_cases.columns
  ]
  st.dataframe(similar_cases[available_columns].tail(20), use_container_width=True)
else:
  st.info("No similar historical cases found.")

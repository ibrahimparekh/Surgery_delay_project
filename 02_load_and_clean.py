import pandas as pd

delay = pd.read_csv("1.0 Release Case Delay 1 Year.csv")
preop = pd.read_csv("1.0 Release Preop 1 Year.csv")
post  = pd.read_csv("1.0 Release Post 1 Year.csv")

print(delay.shape, preop.shape, post.shape)

import numpy as np

for name, df in [("delay", delay), ("preop", preop), ("post", post)]:
    print(f"--- {name}: {df.shape[0]} rows, {df.shape[1]} columns ---")
    summary = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing %": (df.isna().mean() * 100).round(1),
    })
    print(summary.to_string())
    print()

# 1. Drop a column that is 100% empty
preop = preop.drop(columns=["Enter Registration to Registration Complete"])

# 2. Remove exact duplicate rows
preop = preop.drop_duplicates()
post = post.drop_duplicates()

# 3. Impossible durations (negative, or more than 24 hours) become "missing"
dur_cols = [c for c in preop.columns
            if c not in ["Visit Number", "Procedure Code", "Procedure Location", "ST ID"]]
for c in dur_cols:
    preop.loc[(preop[c] < 0) | (preop[c] > 1440), c] = np.nan

print(preop.shape, post.shape)

# A case is "delayed" if its ST ID appears in the delay file
delayed_st = set(delay["ST ID"])
preop["Delayed"] = preop["ST ID"].isin(delayed_st).astype(int)

print(preop["Delayed"].value_counts())
print("Delay rate:", round(preop["Delayed"].mean(), 3))

# Keep only what we need from the Post file, one row per visit + procedure
post_small = post[["Visit Number", "Procedure Code",
                   "Scheduled Weekday", "Scheduled Start Time",
                   "Event A-Bed Not Avail", "Event B-Housekeeping",
                   "Event C-Nurse not Ready", "Event D-Transport"]]
post_small = post_small.dropna(subset=["Visit Number"])
post_small = post_small.drop_duplicates(["Visit Number", "Procedure Code"])

# Rows with no Visit Number can't be matched, so drop them
preop_v = preop.dropna(subset=["Visit Number"])

data = preop_v.merge(post_small, on=["Visit Number", "Procedure Code"], how="left")

print("Rows:", len(data))
print("Share with weekday/time:", round(data["Scheduled Weekday"].notna().mean(), 3))

# Make an explicit copy to avoid SettingWithCopyWarning
data = data.copy()

# Turn "11:00" into a number like 11.0 (and "7:45" into 7.75)
t = data["Scheduled Start Time"].str.split(":", expand=True).astype(float)
data["Start Hour"] = t[0] + t[1] / 60

# Keep only rows where weekday and time are known
data = data.dropna(subset=["Scheduled Weekday", "Start Hour"])

# Weekend flag
data["Is Weekend"] = data["Scheduled Weekday"].isin(["Saturday", "Sunday"]).astype(int)

print(data.shape)
print("Delay rate:", round(data["Delayed"].mean(), 3))

data.to_csv("model_data.csv", index=False)
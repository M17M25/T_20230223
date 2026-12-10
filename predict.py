import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "final_model.joblib"
NUMERIC_COLUMNS = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]
CATEGORICAL_COLUMNS = [
    "pickup_zone",
    "dropoff_zone",
    "weather",
    "payment_method",
    "service_level",
]
INPUT_COLUMNS = (
    ["trip_id", "customer_id", "driver_id", "request_ts"]
    + NUMERIC_COLUMNS
    + CATEGORICAL_COLUMNS
)
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]
DRIVER_COLUMNS = ["experience_months", "vehicle_type", "rating_avg"]
FEATURES = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "experience_months",
    "rating_avg",
    "hour",
    "day_of_week",
    "is_night",
    "weather_missing",
    "rating_avg_missing",
    "pickup_zone",
    "dropoff_zone",
    "weather",
    "payment_method",
    "service_level",
    "vehicle_type",
]
EST_FARE_SHIFT_THRESHOLD = 1000.0
EST_FARE_PER_KM_CAP = 300.0


def bundle_get(bundle, *names):
    for name in names:
        if name in bundle:
            return bundle[name]
    raise KeyError(names[0])


def repair_est_fare_unit_shift(frame, threshold, divisor, per_km_cap):
    out = frame.copy()
    fare = pd.to_numeric(out["est_fare"], errors="coerce")
    distance = pd.to_numeric(out["distance_km"], errors="coerce").where(
        lambda series: series > 0
    )
    per_km = fare / distance
    shifted = ((fare > threshold) | (per_km > per_km_cap)).fillna(False).astype(bool)
    if shifted.any():
        out.loc[shifted, "est_fare"] = fare[shifted] / divisor
    return out


def normalise_zone_values(series, legacy_zone_map):
    values = series.astype("string").str.strip().tolist()
    return pd.Series(
        [
            legacy_zone_map.get(value, value) if pd.notna(value) else np.nan
            for value in values
        ],
        index=series.index,
        dtype=object,
    )


def driver_lookup(drivers):
    if isinstance(drivers, pd.DataFrame) and "driver_id" in drivers.columns:
        return drivers.set_index("driver_id")
    return drivers


def attach_driver_columns(frame, drivers):
    out = frame.copy()
    table = driver_lookup(drivers)
    raw_ids = out["driver_id"]
    numeric_ids = pd.to_numeric(raw_ids, errors="coerce")
    for column in DRIVER_COLUMNS:
        lookup = table[column]
        if pd.api.types.is_numeric_dtype(lookup.index):
            out[column] = numeric_ids.map(lookup)
        else:
            out[column] = raw_ids.astype("string").str.strip().map(lookup)
    return out


def build_design(frame, bundle):
    out = frame.copy()
    for column in NUMERIC_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = repair_est_fare_unit_shift(
        out,
        EST_FARE_SHIFT_THRESHOLD,
        float(bundle_get(bundle, "fare_unit_factor", "est_fare_unit_divisor")),
        EST_FARE_PER_KM_CAP,
    )
    legacy_zone_map = bundle_get(bundle, "legacy_zone_map", "legacy_map")
    for column in ["pickup_zone", "dropoff_zone"]:
        out[column] = normalise_zone_values(out[column], legacy_zone_map)
    timestamps = pd.to_datetime(out["request_ts"], errors="coerce")
    out["hour"] = timestamps.dt.hour.astype("float")
    out["day_of_week"] = timestamps.dt.day_of_week.astype("float")
    out["is_night"] = out["hour"].isin(NIGHT_HOURS).astype("float")
    out = attach_driver_columns(out, bundle_get(bundle, "drivers", "drivers_info"))
    out["weather_missing"] = out["weather"].isna().astype("float")
    out["rating_avg_missing"] = out["rating_avg"].isna().astype("float")
    return out[FEATURES]


def predict(frame, bundle):
    if len(frame) == 0:
        return np.zeros(0, dtype=float)
    design = build_design(frame, bundle)
    matrix = bundle["preprocessor"].transform(design)
    probabilities = bundle["model"].predict_proba(matrix)[:, 1]
    return np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    for column in INPUT_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    bundle = joblib.load(MODEL_PATH)
    probabilities = predict(frame, bundle)

    pd.DataFrame(
        {
            "trip_id": frame["trip_id"].to_numpy(),
            "p_fail": probabilities,
        }
    ).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

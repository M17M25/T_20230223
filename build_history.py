import sys, os, pandas as pd

pack = None
trips_only = False
for arg in sys.argv[1:]:
    if arg == "--trips-only":
        trips_only = True
    else:
        pack = arg

if pack is None:
    sys.exit("Usage: python build_history.py <pack_folder> [--trips-only]")

trips = pd.read_csv(os.path.join(pack, "trips.csv"))
frames = [trips]
if not trips_only:
    recent = pd.read_csv(os.path.join(pack, "recent_labelled.csv"))
    frames.append(recent)

combined = pd.concat(frames, ignore_index=True)
completed = combined[combined["request_failed"] == 0]
counts = completed.groupby("customer_id").size().reset_index(name="completed_trips")

out_name = "customer_history_trips_only.csv" if trips_only else "customer_history.csv"
counts.to_csv(out_name, index=False)
print("wrote", out_name, "rows:", len(counts))

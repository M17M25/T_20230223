import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy as pf

LAM_VALUES = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]


def load_data(pack_path):
    out = {}
    names = ["trips", "recent_labelled", "holdout_inputs", "zones", "drivers", "customers"]
    for name in names:
        file_path = os.path.join(pack_path, name + ".csv")
        out[name] = pd.read_csv(file_path)
    return out


def load_history(file_name):
   
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
    if not os.path.exists(path):
        sys.exit(f"Missing {file_name}. Run first:  python build_history.py PACK_FOLDER" +
                 ("  --trips-only" if "trips_only" in file_name else ""))
    return pd.read_csv(path).set_index("customer_id")["completed_trips"]


def calc_cost(actions):
    total = 0
    for act in actions:
        total += pf.COST[act]
    return int(total)


def calc_est_benefit(probs, losses, actions):
    total = 0.0
    for i in range(len(actions)):
        act = actions[i]
        if act != "NO_ACTION":
            val = pf.eib([probs[i]], [losses[i]], act)[0]
            total += float(val)
    return float(total)


def calc_sim_benefit(y_true, losses, actions):
    total = 0.0
    for i in range(len(actions)):
        act = actions[i]
        if act != "NO_ACTION":
            val = y_true[i] * pf.EFF[act] * losses[i] - pf.COST[act]
            total += float(val)
    return float(total)


def recall_at_share(y_true, probabilities, share=0.15):
    n_review = max(1, int(round(len(probabilities) * share)))
    order = np.argsort(-probabilities)[:n_review]
    positives = int(np.asarray(y_true).sum())
    if positives == 0:
        return 0.0
    return float(np.asarray(y_true)[order].sum() / positives)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--predictions", required=True, help="Task 3b holdout_predictions.csv (trip_id,p_fail)")
    parser.add_argument("--validation-predictions", required=True, help="Task 3 HGB predictions for recent_labelled.csv (trip_id,p_fail)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = load_data(args.pack)
    trips_df = data["trips"]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    segments_path = os.path.join(script_dir, "segments.csv")
    segments_df = pd.read_csv(segments_path) if os.path.exists(segments_path) else None
    seg_map = segments_df.set_index("customer_id")["cluster"].to_dict() if segments_df is not None else {}
    zone_map = {str(k).strip(): v for k, v in data["zones"].set_index("zone_name")["zone_type"].to_dict().items()}
    recent_df = data["recent_labelled"]
    holdout_df = data["holdout_inputs"]

    val_pred = pd.read_csv(args.validation_predictions)
    val_frame = recent_df[["trip_id", "request_failed"]].merge(val_pred, on="trip_id", how="left", validate="one_to_one")
    if val_frame["p_fail"].isna().any():
        missing = int(val_frame["p_fail"].isna().sum())
        raise SystemExit(f"Validation predictions are missing p_fail for {missing} recent_labelled rows")
    if not val_frame["p_fail"].between(0, 1).all():
        raise SystemExit("Validation p_fail values must be between 0 and 1")
    rec_clean = recent_df.reset_index(drop=True)
    p_val = val_frame["p_fail"].to_numpy(float)
    y_val = val_frame["request_failed"].to_numpy(int)
    hist_trips = load_history("customer_history_trips_only.csv")
    _, loss_val = pf.est_loss(rec_clean, hist_trips)
    has_lam = hasattr(pf, "LAM")
    old_lam = getattr(pf, "LAM", None)

    table_rows = []
    for base_name in ["no_action", "top_risk_contact", "cost_aware"]:
        acts = pf.POLICIES[base_name](rec_clean, p_val, loss_val)
        est_b = calc_est_benefit(p_val, loss_val, acts)
        sim_b = calc_sim_benefit(y_val, loss_val, acts)
        n_act = int((acts != "NO_ACTION").sum())
        c_act = calc_cost(acts)
        table_rows.append((base_name, None, est_b, sim_b, n_act, c_act))

    if has_lam:
        for lam in LAM_VALUES:
            pf.LAM = lam
            acts = pf.proposed(rec_clean, p_val, loss_val)
            est_b = calc_est_benefit(p_val, loss_val, acts)
            sim_b = calc_sim_benefit(y_val, loss_val, acts)
            n_act = int((acts != "NO_ACTION").sum())
            c_act = calc_cost(acts)
            table_rows.append(("proposed", lam, est_b, sim_b, n_act, c_act))
    else:
        acts = pf.proposed(rec_clean, p_val, loss_val)
        est_b = calc_est_benefit(p_val, loss_val, acts)
        sim_b = calc_sim_benefit(y_val, loss_val, acts)
        n_act = int((acts != "NO_ACTION").sum())
        c_act = calc_cost(acts)
        table_rows.append(("proposed", None, est_b, sim_b, n_act, c_act))

    val_table = pd.DataFrame(
        table_rows,
        columns=["policy", "lam", "est_benefit", "sim_benefit", "n_actions", "cost"],
    )
    val_table.to_csv(os.path.join(args.out, "part2_validation_table.csv"), index=False)
    print(val_table.round(2).to_string(index=False))

    best_lam = None
    if has_lam:
        prop_only = val_table[val_table["policy"] == "proposed"]
        best_idx = prop_only["sim_benefit"].idxmax()
        best_lam = float(prop_only.loc[best_idx, "lam"])
        pf.LAM = best_lam
        print("chosen LAM:", best_lam)
        if best_lam != old_lam:
            print("NOTE: policy.py has LAM =", old_lam, "; change it to LAM =", best_lam)

    pf.LAM = best_lam if best_lam is not None else getattr(pf, "LAM", 0.25)

    val_segments = rec_clean["customer_id"].map(lambda c: seg_map.get(c, -1)).fillna(-1).astype(int).to_numpy()

    acts_wo = pf.proposed(rec_clean, p_val, loss_val)
    pf.check(rec_clean, acts_wo)
    sim_wo = calc_sim_benefit(y_val, loss_val, acts_wo)

    loss_seg = loss_val.copy().astype(float)
    cluster_means = {}
    for cl in set(val_segments.tolist()):
        mask = val_segments == cl
        if mask.any():
            cluster_means[cl] = float(np.mean(loss_val[mask]))
    global_mean = float(np.mean(loss_val))
    for i in range(len(loss_seg)):
        loss_seg[i] = cluster_means.get(int(val_segments[i]), global_mean)
    acts_w = pf.proposed(rec_clean, p_val, loss_seg)
    pf.check(rec_clean, acts_w)
    sim_w = calc_sim_benefit(y_val, loss_val, acts_w)

    difference = float(sim_w - sim_wo)

    def _contrib(y, loss, acts):
        out = np.zeros(len(acts), dtype=float)
        for i, a in enumerate(acts):
            if a != "NO_ACTION":
                out[i] = y[i] * pf.EFF[a] * loss[i] - pf.COST[a]
        return out

    diff_per = _contrib(y_val, loss_val, acts_w) - _contrib(y_val, loss_val, acts_wo)
    rng_boot = np.random.default_rng(42)
    boots = []
    for _ in range(1000):
        idx = rng_boot.integers(0, len(diff_per), size=len(diff_per))
        boots.append(float(diff_per[idx].sum()))
    difference_std = float(np.std(boots, ddof=1))

    if difference > 2 * difference_std:
        claim = "helps"
    elif difference < -2 * difference_std:
        claim = "hurts"
    else:
        claim = "no_difference"

    explanation = (
        "Comparing the proposed policy with segment-averaged loss against the same policy "
        "without segments on validation data shows whether customer clusters change decisions. "
        "Cluster labels are arbitrary, so no gain is expected unless clusters capture loss differences."
    )

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    n_val = len(p_val)
    split_idx = n_val // 2
    fit_mask = np.arange(n_val) < split_idx
    score_mask = ~fit_mask
    iso.fit(p_val[fit_mask], y_val[fit_mask])
    p_cal = iso.predict(p_val[score_mask])
    brier_before = float(np.mean((p_val[score_mask] - y_val[score_mask]) ** 2))
    brier_after = float(np.mean((p_cal - y_val[score_mask]) ** 2))
    calibration = {
        "method": "isotonic",
        "split": "validation first half for fitting, second half for scoring",
        "brier_before": brier_before,
        "brier_after": brier_after,
    }

    point_rec = recall_at_share(y_val, p_val, 0.15)
    rng_unc = np.random.default_rng(7)
    boots_rec = []
    for _ in range(1000):
        idx = rng_unc.integers(0, n_val, size=n_val)
        boots_rec.append(recall_at_share(y_val[idx], p_val[idx], 0.15))
    uncertainty = {
        "metric": "recall_at_15",
        "point": float(point_rec),
        "ci_low": float(np.percentile(boots_rec, 2.5)),
        "ci_high": float(np.percentile(boots_rec, 97.5)),
        "method": "bootstrap",
        "n_resamples": 1000,
    }

    zone_types = rec_clean["pickup_zone"].astype(str).str.strip().map(zone_map)
    n_review = max(1, int(round(len(p_val) * 0.15)))
    top_idx = set(np.argsort(-p_val)[:n_review])
    is_top = np.array([i in top_idx for i in range(len(p_val))])
    miss_rate = {}
    for zt in sorted(zone_types.dropna().unique()):
        mask = (zone_types == zt).to_numpy()
        tp = int(((y_val == 1) & is_top & mask).sum())
        fn = int(((y_val == 1) & (~is_top) & mask).sum())
        denom = tp + fn
        miss_rate[str(zt)] = float(fn / denom) if denom > 0 else 0.0
    worst_group = max(miss_rate, key=lambda k: miss_rate[k]) if miss_rate else ""
    error_by_group = {
        "group": "pickup_zone_type",
        "miss_rate": miss_rate,
        "worst_group": worst_group,
    }

    segments_analysis_partial = {
        "validation": "recent_labelled (validation split; train on trips)",
        "policy_without_segments_sim": float(sim_wo),
        "policy_with_segments_sim": float(sim_w),
        "difference": difference,
        "difference_std": difference_std,
        "claim": claim,
        "explanation": explanation,
    }

    print("Validation predictions loaded from Task 3:", args.validation_predictions)

    pred_df = pd.read_csv(args.predictions)
    merged = holdout_df[["trip_id"]].merge(pred_df, on="trip_id", how="left", validate="one_to_one")
    if merged["p_fail"].isna().any():
        missing = int(merged["p_fail"].isna().sum())
        raise SystemExit(f"Holdout predictions are missing p_fail for {missing} requests")
    p_hold = merged["p_fail"].to_numpy(float)

    assert len(p_hold) == len(holdout_df)
    assert not np.isnan(p_hold).any()
    assert ((p_hold >= 0) & (p_hold <= 1)).all()

    full_hist = load_history("customer_history.csv")                
    done_trips, loss_hold = pf.est_loss(holdout_df, full_hist)

    plans = {}
    detail = {}
    for pol_name, pol_fn in pf.POLICIES.items():
        acts = pol_fn(holdout_df, p_hold, loss_hold)
        pf.check(holdout_df, acts)
        plans[pol_name] = acts

        counts_by_act = {}
        for a in pf.ACTIONS[1:]:
            counts_by_act[a] = int((acts == a).sum())

        detail[pol_name] = {
            "est_benefit": round(calc_est_benefit(p_hold, loss_hold, acts), 2),
            "n_actions": int((acts != "NO_ACTION").sum()),
            "total_cost": calc_cost(acts),
            "by_action": counts_by_act,
        }
        print(pol_name, detail[pol_name])

    holdout_segments = holdout_df["customer_id"].map(lambda c: seg_map.get(c, -1)).fillna(-1).astype(int).to_numpy()
    segment_table = []
    for cl in sorted(set(holdout_segments.tolist())):
        mask = holdout_segments == cl
        n = int(mask.sum())
        mean_loss = float(np.mean(loss_hold[mask])) if n else 0.0
        share = float((plans["proposed"][mask] != "NO_ACTION").mean()) if n else 0.0
        segment_table.append({"cluster": int(cl), "n_requests": n, "mean_est_loss": mean_loss, "share_actioned": share})
    segments_analysis = dict(segments_analysis_partial)
    segments_analysis["segment_table"] = segment_table

    per_action = {}
    for act in pf.ACTIONS[1:]:
        ben_arr = pf.eib(p_hold, loss_hold, act)
        elig = pf.eligible(holdout_df, act)
        pos_mask = elig & (ben_arr > 0)
        per_action[act] = {
            "eligible": int(elig.sum()),
            "positive_benefit": int(pos_mask.sum()),
            "mean_benefit_eligible": round(float(ben_arr[elig].mean()), 3),
            "max_benefit": round(float(ben_arr[elig].max()), 2),
        }

    n_req = len(holdout_df)
    if has_lam:
        pol_title = f"cost_penalised_benefit_rank (lambda={best_lam})"
    else:
        pol_title = "proposed (policy.py of the team)"

    est_ben_map = {}
    for k in ["no_action", "top_risk_contact", "cost_aware", "proposed"]:
        est_ben_map[k] = detail[k]["est_benefit"]

    results = {
        "validation_lambda": best_lam,
        "decision": {
            "rules_version": "V4",
            "policy_name": pol_title,
            "public_holdout": {
                "n_requests": n_req,
                "capacity": pf.capacity(n_req),
                "budget": pf.budget(n_req),
                "n_actions": detail["proposed"]["n_actions"],
                "total_cost": detail["proposed"]["total_cost"],
                "est_benefit": est_ben_map,
            },
            "segments_analysis": segments_analysis,
            "calibration": calibration,
            "uncertainty": uncertainty,
            "error_by_group": error_by_group,
        },
        "detail": detail,
        "per_action_benefit": per_action,
    }

    res_path = os.path.join(args.out, "results_part2.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_cols = {
        "trip_id": holdout_df["trip_id"],
        "p_fail": p_hold,
        "completed_trips": done_trips.astype(int),
        "est_loss": loss_hold,
    }
    for k, v in plans.items():
        save_cols["action_" + k] = v

    actions_out = pd.DataFrame(save_cols)
    actions_out.to_csv(os.path.join(args.out, "holdout_actions_by_policy.csv"), index=False)
    print("Saved results to:", os.path.abspath(res_path))


if __name__ == "__main__":
    main()
"""SENSOR-004 calibration study script, prepared before the recording.

It continues SENSOR-002. The deployed model (results/sensor_002, copied from the SENSOR-002 deliverables) is the
logistic regression with balanced class weights selected in SENSOR-001, with the decision threshold 0.5 kept in
SENSOR-002. The client now wants to budget maintenance from its probabilities.

This file only sets up the study and holds generic tools: the data, the deployed model, the SENSOR-001 device folds
with the leakage guard, the limits, a function that applies a calibration map, the cross-fitting of a map on the
device folds, the expected calibration error, the measures of one option, and the functions that write the frozen files, read the new devices once and write the chart
and report. The study itself (out-of-fold scoring, the six options, the comparison with the flag check against the
limits, the choice and the stability of the carried threshold) is written
during the recording, at the end of this file, with the calibration map in src/error_analysis.py.

Run from the project root: python run_calibration_study.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src import bootstrap as bs, device_data as dd, error_analysis as ea, experiment_tracking as et
from src import model_training as mt, pdf_export as pe, visualization as vz
from src.data_processing import FrameworkError

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
cfg = dd.load_study_config()
e, c, out = cfg["experiment"], cfg["calibration"], dd.ensure_output_dirs(cfg, "calibration_study")
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y.to_numpy(), dev.groups
k, seed = e["cv_folds"], e["cv_seed"]
previous = Path("results/sensor_002")
deployed = joblib.load(previous / "model.joblib")              # SENSOR-002 final output 4: pipeline, config, threshold
sensor_002 = json.loads((previous / "threshold_decision.json").read_text())  # SENSOR-002 final output 3
t = float(deployed["threshold"])                               # the deployed decision threshold
budget_max = c["limits"]["budget_error_max"]                   # predicted total within 5% of the observed total
flags_min = c["limits"]["same_flags_min"]                      # at least 99% of the flags unchanged
f1_se = sensor_002["se"]                                       # F1 may drop by at most the SENSOR-002 standard error
splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, g))
for f, (tr, te) in enumerate(splits):
    if np.intersect1d(g.iloc[tr], g.iloc[te]).size:
        raise FrameworkError(f"Fold {f}: a device is in both the training and the validation fold.")


def calibrate(m, s):
    """Apply a map returned by ea.calibration_map to raw probabilities `s`."""
    s = np.asarray(s, dtype=float)
    if isinstance(m, IsotonicRegression):
        return m.predict(s)
    return m.predict_proba(np.log(s / (1 - s)).reshape(-1, 1))[:, 1]


def cross_fit(scores, method):
    """Cross-fit a map (ea.calibration_map, written during the recording) on the device folds: for each fold, fit
    the map on the four other folds and apply it to this fold, so no score is corrected by a map that saw it. The
    threshold t goes through the same fold's map. Returns the calibrated probabilities and, for each measurement,
    the carried threshold of its fold."""
    p, carried = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in splits:
        m = ea.calibration_map(scores[tr], y[tr], method)
        p[te], carried[te] = calibrate(m, scores[te]), calibrate(m, [t])[0]
    return p, carried


def ece(p, labels):
    """Expected calibration error: in bins of predicted probability, |mean predicted - observed rate|, weighted."""
    bins = c["ece_bins"]
    which = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)) - 1, 0, bins - 1)
    return float(sum((which == b).mean() * abs(p[which == b].mean() - labels[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def metrics(p, flags, ref, labels=y):
    """Measures of one option: budget error (summed probabilities against observed failures), Brier score, expected
    calibration error, F1 of the flags, and share of flags identical to the reference flags `ref`."""
    return {"budget_error": p.sum() / labels.sum() - 1, "brier": brier_score_loss(labels, p),
            "ece": ece(p, labels), "f1": f1_score(labels, flags), "same_flags": (flags == ref).mean()}


def freeze(table, method, scores):
    """Fit the chosen map (ea.calibration_map, written during the recording) on the out-of-fold scores of all 300
    devices, carry the threshold through it, then write the comparison (CSV), the decision (JSON) and the final model
    with its map and carried threshold (joblib), before any new device is read. fresh_test only opens the new devices
    for this decision."""
    m = ea.calibration_map(scores, y, method)
    carried = float(calibrate(m, [t])[0])
    rows = table.reset_index(names="option")
    records = [{key: bool(v) if isinstance(v, (bool, np.bool_)) else v for key, v in r.items()}
               for r in rows.to_dict(orient="records")]
    decision = {"method": method, "threshold_before": t, "threshold_carried": round(carried, 6),
                "config": deployed["config"],
                "limits": {"budget_error_max": budget_max, "same_flags_min": flags_min, "f1_drop_max": f1_se},
                "cv": "StratifiedGroupKFold on device_id (SENSOR-001 folds), maps cross-fitted on the same folds",
                "comparison": records}
    et.write_csv_atomic(rows, out["root"] / "calibration_comparison.csv")
    et.write_json_atomic(decision, out["root"] / "calibration_decision.json")
    et.save_joblib_atomic({"pipeline": deployed["pipeline"], "config": deployed["config"], "calibration": m,
                           "method": method, "threshold": carried}, out["models"] / "model.joblib")
    print(f"Frozen: {method}, threshold {t} carried over to {carried:.4f}. No new device has been read.")
    return decision


def fresh_test(decision):
    """Score the 200 new devices once with the deployed pipeline, raw and calibrated, with `metrics`, and a 95% interval of the budget error from a bootstrap of whole devices. The result is stored:
    later runs reuse it and never open the new devices again."""
    stored = out["root"] / "fresh_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "calibration_decision.json").read_text())
        new = dd.load_fresh_devices(cfg, acknowledge_final_evaluation=frozen["method"] == decision["method"],
                                    section=c["new_devices_section"])
        model = joblib.load(out["models"] / "model.joblib")
        raw = deployed["pipeline"].predict_proba(new.X)[:, 1]
        cal = calibrate(model["calibration"], raw)
        labels, before = new.y.to_numpy(), raw >= t
        boot = [(raw[i].sum() / labels[i].sum() - 1, cal[i].sum() / labels[i].sum() - 1)
                for i in bs.group_bootstrap_indices(new.groups, e["n_bootstrap"], e["bootstrap_seed"])]
        et.write_json_atomic({"observed": int(labels.sum()), "predicted_raw": float(raw.sum()),
                              "predicted_calibrated": float(cal.sum()),
                              "raw": metrics(raw, before, before, labels),
                              "calibrated": metrics(cal, cal >= model["threshold"], before, labels),
                              "raw_budget_ci95": np.percentile([b[0] for b in boot], [2.5, 97.5]),
                              "calibrated_budget_ci95": np.percentile([b[1] for b in boot], [2.5, 97.5])}, stored)
    r = json.loads(stored.read_text())
    a, b, (lo, hi) = r["raw"], r["calibrated"], r["calibrated_budget_ci95"]
    print(f"200 new devices: {r['observed']} failures observed; predicted {r['predicted_raw']:.0f} before "
          f"({a['budget_error']:+.1%}), {r['predicted_calibrated']:.0f} after ({b['budget_error']:+.1%}, 95% interval "
          f"{lo:+.1%} to {hi:+.1%}); Brier {a['brier']:.4f} -> {b['brier']:.4f}; F1 {a['f1']:.3f} -> {b['f1']:.3f}; "
          f"identical flags {b['same_flags']:.1%}")
    return r


def write_report(table, decision, fresh, options):
    """Chart and PDF report: reliability by score range of the deployed probabilities and of the chosen map with the
    carried threshold (300 devices, cross-fitted; `options` maps each option name to its probabilities and threshold),
    then predicted against observed failures on the new devices."""
    raw = np.asarray(options["deployed"][0], dtype=float)
    cal = np.asarray(options[decision["method"] + ", carried"][0], dtype=float)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for values, label, color in ((raw, "deployed", vz.CATEGORICAL[1]), (cal, decision["method"], vz.CATEGORICAL[0])):
        bins = pd.qcut(values, 10, labels=False, duplicates="drop")
        frame = pd.DataFrame({"p": values, "y": y, "bin": bins}).groupby("bin").mean()
        left.plot(frame.p, frame.y, marker="o", color=color, label=label)
    left.plot([0, 1], [0, 1], color="#9aa0a6", linestyle="--", linewidth=1, label="perfect")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    vz._style(left, "Reliability (300 devices, out-of-fold)", "Mean predicted probability", "Observed failure rate")
    lo, hi = fresh["calibrated_budget_ci95"]
    observed, after = fresh["observed"], fresh["predicted_calibrated"]
    right.bar(range(3), [fresh["predicted_raw"], after, observed], width=0.6,
              color=[vz.CATEGORICAL[1], vz.CATEGORICAL[0], "#3c4043"])
    right.errorbar(1, after, color=vz.TEXT, capsize=4,
                   yerr=[[max(0.0, after - observed * (1 + lo))], [max(0.0, observed * (1 + hi) - after)]])
    right.set_xticks(range(3), ["predicted\n(deployed)", f"predicted\n({decision['method']})", "observed"])
    vz._style(right, "200 new devices: failures", "", "Number of failing measurements")
    fig.tight_layout()
    png = out["figures"] / "calibration.png"
    fig.savefig(png)
    plt.close(fig)
    a, b = fresh["raw"], fresh["calibrated"]
    rows = [f"{o}: budget error {r.budget_error:+.1%}, Brier {r.brier:.4f}, ECE {r.ece:.4f}, F1 {r.f1:.3f}, "
            f"identical flags {r.same_flags:.1%}, within the limits: {'yes' if r.ok else 'no'}"
            for o, r in table.iterrows()]
    text = "\n".join([*rows,
        f"Limits: budget error within {budget_max:.0%}, at least {flags_min:.0%} identical flags, F1 drop at most "
        f"{f1_se} (SENSOR-002 standard error).",
        f"Decision: {decision['method']} map fitted on the out-of-fold scores of the 300 devices; threshold "
        f"{decision['threshold_before']} carried over to {decision['threshold_carried']:.4f}.",
        f"200 new devices: {observed} failures observed; {fresh['predicted_raw']:.0f} predicted before "
        f"({a['budget_error']:+.1%}), {after:.0f} after ({b['budget_error']:+.1%}, 95% interval "
        f"{lo:+.1%} to {hi:+.1%}); Brier {a['brier']:.4f} -> {b['brier']:.4f}; F1 {a['f1']:.3f} -> {b['f1']:.3f}; "
        f"identical flags {b['same_flags']:.1%}.",
        "Limits of the study: synthetic data, one deployed model, one CV seed, 200 new devices; the map is fitted on "
        "out-of-fold scores of fold models and applied to the model refitted on all 300 devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-004 calibration study report",
                 [pe.Section("Findings", text, [png])])
    print("Chart and report written.")



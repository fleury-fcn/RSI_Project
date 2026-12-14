"""SENSOR-004 calibration study script, prepared before the recording.

It continues SENSOR-002. The deployed model (results/sensor_002, copied from the SENSOR-002 deliverables) is the
logistic regression with balanced class weights selected in SENSOR-001, with the decision threshold 0.5 kept in
SENSOR-002. The client now wants to budget maintenance from its probabilities. The helpers are ready for the study:
out-of-fold probabilities on the SENSOR-001 device folds, the budget check, the comparison of options (each
calibration map cross-fitted on the same device folds, with the threshold kept at 0.5 or carried over through the
map), the files that freeze the decision, one confirmation on 200 new devices, and the chart and report.
The calibration map itself is written in src/error_analysis.py during the study.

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
splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, g))
for f, (tr, te) in enumerate(splits):
    if np.intersect1d(g.iloc[tr], g.iloc[te]).size:
        raise FrameworkError(f"Fold {f}: a device is in both the training and the validation fold.")


def oof(config):
    """Out-of-fold probabilities of `config` on the 300 devices, with the device folds (no device on both sides)."""
    return cross_val_predict(mt.build_pipeline(config, seed), X, y, cv=splits, method="predict_proba")[:, 1]


def calibrate(m, s):
    """Apply a map returned by ea.calibration_map to raw probabilities `s`."""
    s = np.asarray(s, dtype=float)
    if isinstance(m, IsotonicRegression):
        return m.predict(s)
    return m.predict_proba(np.log(s / (1 - s)).reshape(-1, 1))[:, 1]


def ece(p, labels, bins):
    """Expected calibration error: in bins of predicted probability, |mean predicted - observed rate|, weighted."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((which == b).mean() * abs(p[which == b].mean() - labels[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def metrics(p, flags, labels, reference):
    """Budget error (predicted total / observed total - 1), Brier, ECE, F1 of the flags, share of flags identical
    to the deployed model's flags."""
    return {"predicted_total": round(float(p.sum()), 1), "observed_total": int(labels.sum()),
            "budget_error": float(p.sum() / labels.sum() - 1), "brier": brier_score_loss(labels, p),
            "ece": ece(p, labels, c["ece_bins"]), "f1": f1_score(labels, flags),
            "same_flags": float((flags == reference).mean())}


def budget(scores, threshold):
    """What the client sees today: summed probabilities against the observed number of failures."""
    m = metrics(scores, scores >= threshold, y, scores >= threshold)
    print(f"300 devices, out-of-fold: {m['predicted_total']:.0f} failures predicted, {m['observed_total']} observed "
          f"(budget error {m['budget_error']:+.1%}); mean probability {scores.mean():.3f}, observed rate {y.mean():.3f}; "
          f"Brier {m['brier']:.4f}, ECE {m['ece']:.4f}, F1 at {threshold} {m['f1']:.3f}")
    return m


def compare(scores, methods):
    """One row per option. Each calibration map is cross-fitted: fitted on the out-of-fold scores of four device
    folds, applied to the fifth. 'kept' applies the old threshold to the calibrated probabilities; 'carried' uses the
    old threshold passed through the same map."""
    t = float(deployed["threshold"])
    reference = scores >= t
    rows = {"deployed (no calibration)": metrics(scores, reference, y, reference)}
    unweighted = {**deployed["config"], "class_weight": None}
    s = oof(unweighted)
    rows["refit without class weights"] = metrics(s, s >= t, y, reference)
    for method in methods:
        p, carried = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in splits:
            m = ea.calibration_map(scores[tr], y[tr], method)
            p[te], carried[te] = calibrate(m, scores[te]), calibrate(m, [t])[0]
        rows[f"{method}, threshold kept at {t}"] = metrics(p, p >= t, y, reference)
        rows[f"{method}, threshold carried over"] = metrics(p, p >= carried, y, reference)
    table = pd.DataFrame(rows).T.apply(pd.to_numeric)
    table["f1_change"] = table.f1 - table.f1.iloc[0]
    table.index.name = "option"
    return table.astype({"observed_total": int}).round(4)


def freeze(scores, table, method):
    """Fit the chosen map on all out-of-fold scores, carry the threshold over, and write the comparison (CSV) and
    the decision (JSON) before any new device is read. fresh_test only opens the new devices for this decision."""
    t = float(deployed["threshold"])
    m = ea.calibration_map(scores, y, method)
    carried = float(calibrate(m, [t])[0])
    p = calibrate(m, scores)
    decision = {"method": method, "threshold_before": t, "threshold_carried": round(carried, 6),
                "config": deployed["config"], "same_flags_300_devices": float(((p >= carried) == (scores >= t)).mean()),
                "f1_drop_limit_se_sensor_002": sensor_002.get("se"),
                "cv": "StratifiedGroupKFold on device_id (SENSOR-001 folds), maps cross-fitted on the same folds",
                "comparison": table.reset_index().to_dict(orient="records")}
    et.write_csv_atomic(table.reset_index(), out["root"] / "calibration_comparison.csv")
    et.write_json_atomic(decision, out["root"] / "calibration_decision.json")
    et.save_joblib_atomic({"pipeline": deployed["pipeline"], "config": deployed["config"], "calibration": m,
                           "method": method, "threshold": carried}, out["models"] / "model.joblib")
    print(f"Frozen: {method}, threshold {t} carried over to {carried:.4f}; flags identical on the 300 devices: "
          f"{decision['same_flags_300_devices']:.1%}")
    return decision


def fresh_test(decision):
    """Score the 200 new devices of the third batch once with the deployed pipeline: raw probabilities and
    calibrated ones, with a 95% interval of the budget error from a bootstrap of whole devices. The result is
    stored: later runs reuse it and never open the new devices again."""
    stored = out["root"] / "fresh_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "calibration_decision.json").read_text())
        new = dd.load_fresh_devices(cfg, acknowledge_final_evaluation=frozen["method"] == decision["method"],
                                    section="fresh_devices_3")
        model = joblib.load(out["models"] / "model.joblib")
        raw = deployed["pipeline"].predict_proba(new.X)[:, 1]
        cal = calibrate(model["calibration"], raw)
        labels, before = new.y.to_numpy(), raw >= decision["threshold_before"]
        boot = [(raw[i].sum() / labels[i].sum() - 1, cal[i].sum() / labels[i].sum() - 1)
                for i in bs.group_bootstrap_indices(new.groups, e["n_bootstrap"], e["bootstrap_seed"])]
        et.write_json_atomic({"raw": metrics(raw, before, labels, before),
                              "calibrated": metrics(cal, cal >= model["threshold"], labels, before),
                              "raw_budget_ci95": np.percentile([b[0] for b in boot], [2.5, 97.5]),
                              "calibrated_budget_ci95": np.percentile([b[1] for b in boot], [2.5, 97.5])}, stored)
    r = json.loads(stored.read_text())
    a, b = r["raw"], r["calibrated"]
    print(f"200 new devices: {a['observed_total']} failures observed; predicted {a['predicted_total']:.0f} before "
          f"({a['budget_error']:+.1%}), {b['predicted_total']:.0f} after ({b['budget_error']:+.1%}, 95% interval "
          f"{r['calibrated_budget_ci95'][0]:+.1%} to {r['calibrated_budget_ci95'][1]:+.1%}); Brier {a['brier']:.4f} -> "
          f"{b['brier']:.4f}; F1 {a['f1']:.3f} -> {b['f1']:.3f}; identical flags {b['same_flags']:.1%}")
    return r


def write_report(table, decision, fresh, scores, note):
    """Chart and PDF report: reliability of the probabilities before and after the chosen map (300 devices,
    cross-fitted), then predicted against observed failures on the new devices."""
    p = np.zeros(len(y))
    for tr, te in splits:
        p[te] = calibrate(ea.calibration_map(scores[tr], y[tr], decision["method"]), scores[te])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for values, label, color in ((scores, "deployed", vz.CATEGORICAL[1]), (p, decision["method"], vz.CATEGORICAL[0])):
        bins = pd.qcut(values, 10, labels=False, duplicates="drop")
        frame = pd.DataFrame({"p": values, "y": y, "bin": bins}).groupby("bin").mean()
        left.plot(frame.p, frame.y, marker="o", color=color, label=label)
    left.plot([0, 1], [0, 1], color="#9aa0a6", linestyle="--", linewidth=1, label="perfect")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    vz._style(left, "Reliability (300 devices, out-of-fold)", "Mean predicted probability", "Observed failure rate")
    a, b = fresh["raw"], fresh["calibrated"]
    lo, hi = fresh["calibrated_budget_ci95"]
    right.bar(range(3), [a["predicted_total"], b["predicted_total"], a["observed_total"]], width=0.6,
              color=[vz.CATEGORICAL[1], vz.CATEGORICAL[0], "#3c4043"])
    right.errorbar(1, b["predicted_total"], color=vz.TEXT, capsize=4,
                   yerr=[[max(0.0, b["predicted_total"] - a["observed_total"] * (1 + lo))],
                         [max(0.0, a["observed_total"] * (1 + hi) - b["predicted_total"])]])
    right.set_xticks(range(3), ["predicted\n(deployed)", f"predicted\n({decision['method']})", "observed"])
    vz._style(right, "200 new devices: failures", "", "Number of failing measurements")
    fig.tight_layout()
    png = out["figures"] / "calibration.png"
    fig.savefig(png)
    plt.close(fig)
    rows = [f"{o}: budget error {r.budget_error:+.1%}, Brier {r.brier:.4f}, ECE {r.ece:.4f}, F1 {r.f1:.3f} "
            f"({r.f1_change:+.3f}), identical flags {r.same_flags:.1%}" for o, r in table.iterrows()]
    text = "\n".join([*rows,
        f"Decision: {decision['method']} map fitted on the out-of-fold scores of the 300 devices; threshold "
        f"{decision['threshold_before']} carried over to {decision['threshold_carried']:.4f}.",
        f"200 new devices: {a['observed_total']} failures observed; {a['predicted_total']:.0f} predicted before "
        f"({a['budget_error']:+.1%}), {b['predicted_total']:.0f} after ({b['budget_error']:+.1%}, 95% interval "
        f"{lo:+.1%} to {hi:+.1%}); Brier {a['brier']:.4f} -> {b['brier']:.4f}; F1 {a['f1']:.3f} -> {b['f1']:.3f}; "
        f"identical flags {b['same_flags']:.1%}.",
        f"Interpretation: {note}",
        "Limits: synthetic data, one deployed model, one CV seed, 200 new devices; the map is fitted on out-of-fold "
        "scores of fold models and applied to the model refitted on all 300 devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-004 calibration study report",
                 [pe.Section("Findings", text, [png])])
    print("Chart and report written.")



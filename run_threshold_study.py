"""SENSOR-002 threshold study script, prepared before the recording.

It continues SENSOR-001. It reads the model selected there and the comparison of the 60 configurations
(results/sensor_001, copied from the SENSOR-001 deliverables), takes the best configuration of each model
family, and lets the framework choose a decision threshold on out-of-fold scores (out_of_fold_scores in
src/model_evaluation.py, choose_threshold in src/error_analysis.py). The helpers are ready for the study: the
side-by-side comparison of row and device folds, the threshold decision with a noise margin, the files that
freeze it, one confirmation on the 200 new devices, and the chart and report.

Run from the project root: python run_threshold_study.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import bootstrap as bs, device_data as dd, error_analysis as ea, experiment_tracking as et
from src import model_evaluation as me, model_training as mt, pdf_export as pe, visualization as vz
from src.data_processing import Task

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
cfg = dd.load_study_config()
e, out = cfg["experiment"], dd.ensure_output_dirs(cfg, "threshold_study")
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups
k, seed = e["cv_folds"], e["cv_seed"]
previous = Path("results/sensor_001")
selected = json.loads((previous / "selected_config.json").read_text())["selected"]
comparison = pd.read_csv(previous / "comparison.csv")
best = comparison.sort_values("device_f1", ascending=False).groupby("family").head(1)
families = {r.family: json.loads(r.config_json) for r in best.itertuples()}


def overlap(cv, groups):
    """Share of validation rows whose device also has rows in the training folds made by `cv`."""
    return float(np.mean([np.isin(groups.iloc[te], groups.iloc[tr]).mean() for tr, te in cv.split(X, y)]))


def promise(task):
    """For the best configuration of each family: the threshold the framework chooses on out-of-fold
    scores of `task`, and the F1 that threshold promises."""
    rows = []
    for family, config in families.items():
        t = ea.choose_threshold(y.to_numpy(), me.out_of_fold_scores(config, task, k, seed))
        rows.append({"family": family, "threshold": t["threshold"], "promised_f1": t["oof_f1_at_threshold"]})
    return pd.DataFrame(rows).set_index("family")


def compare(row, grp):
    """The two `promise` tables side by side, with the distortion: the F1 promised with row folds minus the F1
    promised with device folds."""
    both = row.join(grp, lsuffix="_row", rsuffix="_device")
    both["distortion"] = both.promised_f1_row - both.promised_f1_device
    return both


def decide(scores, splits, c):
    """Keep the default threshold (0.5) or adopt the tuned one? The tuned threshold is adopted only if its
    mean F1 gain over the folds is larger than c standard errors of that gain."""
    tuned = ea.choose_threshold(y.to_numpy(), scores)["threshold"]
    gain = np.array([f1_score(y.iloc[te], scores[te] >= tuned) - f1_score(y.iloc[te], scores[te] >= 0.5)
                     for _, te in splits])
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    adopt = bool(gain.mean() > c * se)
    return {"tuned_threshold": round(float(tuned), 4), "mean_gain": round(float(gain.mean()), 4),
            "se": round(float(se), 4), "c": c, "decision": "tuned" if adopt else "default",
            "threshold": round(float(tuned), 4) if adopt else 0.5}


def freeze(both, decision):
    """Write the comparison by family (CSV) and the decision with its configuration and validation (JSON), before
    any new device is read. fresh_test only opens the new devices for this frozen decision."""
    et.write_csv_atomic(both.reset_index(), out["root"] / "threshold_by_family.csv")
    et.write_json_atomic({**decision, "config": selected, "cv": "StratifiedGroupKFold on device_id"},
                         out["root"] / "threshold_decision.json")


def fresh_test(config, decision):
    """Fit the selected configuration on the 300 development devices and score the 200 new devices once, at
    the default and at the tuned threshold, with intervals from a bootstrap of whole devices. The result is
    stored: later runs reuse it and never open the new devices again."""
    stored = out["root"] / "fresh_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "threshold_decision.json").read_text())
        new = dd.load_fresh_devices(cfg, acknowledge_final_evaluation=frozen["threshold"] == decision["threshold"])
        model = mt.build_pipeline(config, seed).fit(X, y)
        s = me.continuous_scores(model, new.X)
        f1 = lambda i, t: f1_score(new.y.iloc[i], s[i] >= t)
        boot = [(f1(i, decision["threshold"]), f1(i, decision["tuned_threshold"]) - f1(i, 0.5))
                for i in bs.group_bootstrap_indices(new.groups, e["n_bootstrap"], e["bootstrap_seed"])]
        everything = np.arange(len(new.y))
        et.save_joblib_atomic({"pipeline": model, "config": config, "threshold": decision["threshold"]},
                              out["models"] / "model.joblib")
        et.write_json_atomic({"f1_default": f1(everything, 0.5), "f1_tuned": f1(everything, decision["tuned_threshold"]),
                              "f1_chosen": f1(everything, decision["threshold"]),
                              "f1_chosen_ci95": np.percentile([b[0] for b in boot], [2.5, 97.5]),
                              "gain_ci95": np.percentile([b[1] for b in boot], [2.5, 97.5])}, stored)
    r = json.loads(stored.read_text())
    print(f"200 new devices: F1 {r['f1_default']:.3f} at 0.5, {r['f1_tuned']:.3f} at the tuned threshold; "
          f"gain 95% interval [{r['gain_ci95'][0]:.3f}, {r['gain_ci95'][1]:.3f}]")
    return r


def write_report(diag, both, decision, fresh, scores, note):
    """Chart and PDF report. `both` holds, per family, the threshold and promised F1 with row folds and with
    device folds; `scores` are the device-fold out-of-fold scores of the selected model, which give the F1
    promised at the chosen threshold."""
    promised = f1_score(y, scores >= decision["threshold"])
    lo, hi = fresh["f1_chosen_ci95"]
    order = both.sort_values("distortion").index
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    left.hlines(range(len(order)), both.promised_f1_device[order], both.promised_f1_row[order], color="#9aa0a6")
    left.scatter(both.promised_f1_row[order], range(len(order)), color=vz.CATEGORICAL[1], label="row folds", zorder=3)
    left.scatter(both.promised_f1_device[order], range(len(order)), color=vz.CATEGORICAL[0], label="device folds", zorder=3)
    left.set_yticks(range(len(order)), list(order))
    left.legend(frameon=False, fontsize=8, loc="lower right")
    vz._style(left, "Promised F1 at the chosen threshold", "Out-of-fold F1", "")
    labels = ["promised\n(device CV, 0.5)", "new devices\n(0.5)", "new devices\n(tuned)"]
    right.bar(range(3), [promised, fresh["f1_default"], fresh["f1_tuned"]], width=0.6,
              color=[vz.CATEGORICAL[0], vz.CATEGORICAL[2], "#9aa0a6"])
    right.errorbar(1, fresh["f1_chosen"], yerr=[[fresh["f1_chosen"] - lo], [hi - fresh["f1_chosen"]]], color=vz.TEXT,
                   capsize=4)
    right.set_xticks(range(3), labels)
    vz._style(right, "Selected model: promised vs confirmed", "", "F1")
    fig.tight_layout()
    png = out["figures"] / "threshold_promises.png"
    fig.savefig(png)
    plt.close(fig)
    probability = both.drop(index="svm_rbf", errors="ignore")  # SVM thresholds are decision values, not probabilities
    text = "\n".join([
        f"Out-of-fold scores identical with and without device groups: {diag['groups_ignored']} (True before the "
        f"repair: the groups were ignored). With the framework's row folds, {diag['overlap']:.0%} of validation rows "
        f"had their device in training.",
        f"Row folds overstated the promised F1 by {both.distortion.mean():.3f} on average, up to "
        f"{both.distortion.max():.3f} ({both.distortion.idxmax()}); probability thresholds moved by up to "
        f"{(probability.threshold_row - probability.threshold_device).abs().max():.3f}.",
        f"Selected model ({selected['family']}): tuned threshold {decision['tuned_threshold']:.3f}, mean fold gain "
        f"{decision['mean_gain']:.4f} for a standard error of {decision['se']:.4f} (c = {decision['c']}): "
        f"decision {decision['decision']}, threshold {decision['threshold']}.",
        f"200 new devices: F1 {fresh['f1_default']:.3f} at 0.5 and {fresh['f1_tuned']:.3f} at the tuned threshold "
        f"(gain 95% interval [{fresh['gain_ci95'][0]:.3f}, {fresh['gain_ci95'][1]:.3f}]); at the chosen threshold, "
        f"{fresh['f1_chosen']:.3f}, 95% interval [{lo:.3f}, {hi:.3f}], against {promised:.3f} promised by device CV.",
        f"Interpretation: {note}",
        "Limits: synthetic data, one CV seed, one search seed from SENSOR-001, 200 new devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-002 threshold study report", [pe.Section("Findings", text, [png])])
    print("Chart and report written.")



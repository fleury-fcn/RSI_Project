"""SENSOR-005 drift study script, prepared before the recording.

It continues SENSOR-002. The deployed model (results/sensor_002, copied from the SENSOR-002 deliverables) is the
logistic regression with balanced class weights selected in SENSOR-001, with the decision threshold 0.5 kept in
SENSOR-002. It is now rolled out to a second site whose devices run a newer firmware. The first 200 devices have sent
their measurements; their failures are not known yet. Should the deployed model be kept, or retrained?

This file only sets up the study and holds generic tools: the data, the device folds, the deployed model and its
configuration refitted on each device fold, the measurements of the new site WITHOUT their labels, the limits, the
drift of each feature between device means (moves), a per-feature test on rows, a table runner (compare) that
stacks two groups of rows and applies a given drift check with row folds and with device folds, the alert rates at
the deployed threshold, and the functions that freeze the decision, read the labels of the new site once and write
the chart and report, the retrain rule with the configured limits (decide) and the end of the study (finish). The
study itself is written during the recording: drift_check and reliance in src/model_evaluation.py; the no-drift
control, the reliance weighting, the alert rates, the decision and the call of finish at the end of this file.

Run from the project root: python run_drift_study.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict

from src import bootstrap as bs, device_data as dd, experiment_tracking as et, model_evaluation as me
from src import model_training as mt, pdf_export as pe, visualization as vz
from src.data_processing import FrameworkError, Task
from src.experiment_tracking import sha256_file

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
cfg = dd.load_study_config()
e, d, out = cfg["experiment"], cfg["drift"], dd.ensure_output_dirs(cfg, "drift_study")
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups                             # the 300 development devices (first site)
k, seed = e["cv_folds"], e["cv_seed"]                          # the SENSOR-001 device folds
folds = me.checked_splits(Task("deployed", "target", X, y, "development", g), k, seed)  # with the SENSOR-002 guard
previous = Path("results/sensor_002")
deployed = joblib.load(previous / "model.joblib")              # SENSOR-002 final output 4: pipeline, config, threshold
t = float(deployed["threshold"])                               # the deployed decision threshold
detector, limits = d["detector"], d["limits"]                  # drift detector settings and the limits of the rule
fold_models = [(mt.build_pipeline(deployed["config"], seed).fit(X.iloc[tr], y.iloc[tr]), te) for tr, te in folds]
site = cfg[d["new_site_section"]]


def site_measurements():
    """The 200 devices of the second site: features and device ids only. The target column is dropped on reading:
    no label is used before the decision is frozen (label_check reads them once, afterwards)."""
    path = (Path(cfg["_path"]).parent / site["path"]).resolve()
    if sha256_file(path) != site["sha256"]:
        raise FrameworkError(f"{path.name} does not match the checksum in configs/sensor_study.json.")
    frame = pd.read_csv(path, dtype={cfg["dataset"]["device_column"]: str})
    frame = frame.drop(columns=cfg["dataset"]["target_column"])
    if len(frame) != site["expected_rows"] or frame.device_id.nunique() != site["n_devices"]:
        raise FrameworkError(f"{path.name} does not have the expected devices and measurements.")
    return dd.DeviceData(X=frame[dd.feature_columns(frame, cfg)], y=None, groups=frame.device_id, partition="site_2")


new = site_measurements()


def feature_drift(X_old, X_new, groups_old, groups_new):
    """Shift of each feature between device means (one device = one unit), in pooled standard deviations; drifted
    when the shift is beyond two standard errors (sqrt(1/n_old + 1/n_new) devices)."""
    old, now = X_old.groupby(groups_old.values).mean(), X_new.groupby(groups_new.values).mean()
    shift = (now.mean() - old.mean()) / np.sqrt((old.var() + now.var()) / 2)
    return pd.DataFrame({"drift": shift, "drifted": shift.abs() > 2 * np.sqrt(1 / len(old) + 1 / len(now))})


moves = feature_drift(X, new.X, g, new.groups)                  # first site against second site, by feature


def show(table):
    """Print a table, rounded, and return it unchanged."""
    print(table.round(3), "\n")
    return table


def ks_flags(a, b):
    """Per-feature two-sample Kolmogorov-Smirnov tests on rows: how many features look shifted at test_alpha."""
    return int(sum(ks_2samp(a[c], b[c]).pvalue < d["test_alpha"] for c in a.columns))


def compare(half, check):
    """Apply a drift check to two pairs, each with row folds and with device folds: the no-drift control (the two
    halves of the development devices given by `half`) and the first site against the second site. For each pair the
    rows are stacked and labelled side = 0 (first group) or 1 (second group). Adds the number of features that the
    per-feature tests flag. Returns the table and its two device-fold rows (control, second site)."""
    pairs = {"control": (X[half], X[~half], g[half], g[~half]), "site 2": (X, new.X, g, new.groups)}
    rows = []
    for name, (a, b, ga, gb) in pairs.items():
        both = pd.concat([a, b], ignore_index=True)
        side = pd.Series([0] * len(a) + [1] * len(b))
        groups = pd.concat([ga, gb]).reset_index(drop=True)
        for kind in ("row", "device"):
            auc, se = check(both, side, groups if kind == "device" else None, detector, k, seed)
            rows.append({"pair": name, "folds": kind, "tests_flagged": ks_flags(a, b), "auc": auc, "se": se})
    signals = show(pd.DataFrame(rows))
    return signals, signals.iloc[1], signals.iloc[3]


def alert_rates(new_site):
    """Share of measurements flagged at the deployed threshold: first site (out-of-fold on the device folds, so each
    device is scored by a model that never saw it) and second site (deployed pipeline), with the standard error of the
    difference from a bootstrap of whole devices on each side. No label of the second site is used."""
    old = cross_val_predict(mt.build_pipeline(deployed["config"], seed), X, y, cv=folds,
                            method="predict_proba")[:, 1] >= t
    now = deployed["pipeline"].predict_proba(new_site.X)[:, 1] >= t
    se = np.sqrt(sum(np.var([flags[i].mean() for i in bs.group_bootstrap_indices(groups, e["n_bootstrap"],
                                                                                   e["bootstrap_seed"])])
                     for flags, groups in ((old, g), (now, new_site.groups))))
    rates = {"old": float(old.mean()), "new": float(now.mean()), "se": float(se)}
    print(f"Alert rate at {t}: first site {rates['old']:.1%}, second site {rates['new']:.1%} "
          f"(difference {rates['new'] - rates['old']:+.1%}, standard error {rates['se']:.1%})")
    return rates


def freeze(signals, table, rates, decision):
    """Write the drift table (CSV) and the decision (JSON) before any label of the second site is read. label_check
    only opens the labels for this decision."""
    rows = pd.concat([signals.assign(block="signal"),
                      table.reset_index(names="feature").assign(block="feature"),
                      pd.DataFrame([{"block": "alert_rate", **rates}])], ignore_index=True)
    rows["tests_flagged"] = rows["tests_flagged"].astype("Int64")
    weights = table.loc[table.drifted, "reliance"]
    record = {"decision": decision, "threshold": t, "config": deployed["config"], "detector": detector,
              "limits": limits, "signals": signals.to_dict(orient="records"),
              "drifted_features": list(weights.index), "reliance_of_drifted": float(weights.sum()),
              "alert_rates": rates, "labels_read": (out["root"] / "label_check.json").is_file(),
              "cv": "StratifiedGroupKFold on device_id (SENSOR-001 folds); row folds for comparison only"}
    et.write_csv_atomic(rows[["block", *[c for c in rows.columns if c != "block"]]], out["root"] / "drift_table.csv")
    et.write_json_atomic(record, out["root"] / "drift_decision.json")
    print(f"Frozen: {decision}. No label of the second site has been read.")
    return record


def label_check(decision):
    """Read the labels of the second site once, after the decision is frozen, and score the deployed model on them:
    F1 with a 95% interval from a bootstrap of whole devices, against the F1 that SENSOR-002 confirmed. The result is
    stored: later runs reuse it and never read the labels again."""
    stored = out["root"] / "label_check.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "drift_decision.json").read_text())
        if frozen["decision"] != decision["decision"] or frozen["labels_read"]:
            raise FrameworkError("The labels are read once, for the decision written in drift_decision.json.")
        labels = pd.read_csv((Path(cfg["_path"]).parent / site["path"]).resolve(),
                             dtype={cfg["dataset"]["device_column"]: str})
        flags = deployed["pipeline"].predict_proba(labels[new.X.columns])[:, 1] >= t
        truth = labels[cfg["dataset"]["target_column"]].to_numpy()
        boot = [f1_score(truth[i], flags[i]) for i in bs.group_bootstrap_indices(labels.device_id, e["n_bootstrap"],
                                                                                   e["bootstrap_seed"])]
        low, high = np.percentile(boot, [2.5, 97.5])
        ref = d["reference_f1"]
        holds = high < ref if decision["decision"] == "retrain" else high >= ref
        et.write_json_atomic({"f1": f1_score(truth, flags), "f1_ci95": [low, high], "reference_f1": ref,
                              "recall": recall_score(truth, flags), "precision": precision_score(truth, flags),
                              "failure_rate": float(truth.mean()), "alert_rate": float(flags.mean()),
                              "decision": decision["decision"], "decision_holds": bool(holds)}, stored)
        frozen["labels_read"] = True
        et.write_json_atomic(frozen, out["root"] / "drift_decision.json")
    r = json.loads(stored.read_text())
    (low, high), verdict = r["f1_ci95"], "holds" if r["decision_holds"] else "is rejected"
    print(f"Second site, labels read once: F1 {r['f1']:.3f} (95% interval {low:.3f} to {high:.3f}) against "
          f"{r['reference_f1']} confirmed by SENSOR-002; recall {r['recall']:.3f}, precision {r['precision']:.3f}. "
          f"The decision '{r['decision']}' {verdict}.")
    return r


def write_report(signals, table, rates, decision, check):
    """Chart and PDF report: drift and model reliance by feature (left), alert rates and F1 (right)."""
    order = table.drift.abs().sort_values().index
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    pos = np.arange(len(order))
    left.barh(pos + 0.2, table.drift.abs()[order], height=0.4, color=vz.CATEGORICAL[1],
              label="drift (shift of device means, in SD)")
    left.barh(pos - 0.2, table.reliance[order], height=0.4, color=vz.CATEGORICAL[0], label="model reliance (share)")
    left.set_yticks(pos, order)
    left.legend(frameon=False, fontsize=8, loc="lower right")
    vz._style(left, "Drift by feature and the model's reliance on it", "", "")
    lo, hi = check["f1_ci95"]
    values = [rates["old"], rates["new"], check["reference_f1"], check["f1"]]
    right.bar(range(4), values, width=0.6,
              color=[vz.CATEGORICAL[0], vz.CATEGORICAL[1], "#9aa0a6", vz.CATEGORICAL[1]])
    right.errorbar([1, 3], [rates["new"], check["f1"]], color=vz.TEXT, capsize=4, fmt="none",
                   yerr=[[2 * rates["se"], check["f1"] - lo], [2 * rates["se"], hi - check["f1"]]])
    right.set_xticks(range(4), ["alert rate\nfirst site", "alert rate\nsecond site", "F1\nSENSOR-002",
                                "F1\nsecond site"])
    vz._style(right, "Deployed model: alerts (no labels) and F1 (labels read once)", "", "")
    fig.tight_layout()
    png = out["figures"] / "drift.png"
    fig.savefig(png)
    plt.close(fig)
    lines = [f"{r.pair}, {r.folds} folds: drift AUC {r.auc:.3f} (standard error {r.se:.3f}); per-feature tests "
             f"flagging a shift: {r.tests_flagged} of {X.shape[1]}" for r in signals.itertuples()]
    lines += [f"{f}: drift {r.drift:+.2f} SD{' (drifted)' if r.drifted else ''}, reliance {r.reliance:.1%}, "
              f"weighted {r.weighted:.3f}" for f, r in table.iterrows()]
    text = "\n".join([*lines,
        f"Alert rate at {t}: first site {rates['old']:.1%}, second site {rates['new']:.1%}, standard error of the "
        f"difference {rates['se']:.1%}.",
        f"Limits: device-fold AUC at least {limits['auc_min']} with its lower bound (mean - {limits['se_multiplier']} "
        f"SE) above 0.5, drifted features carrying at least {limits['reliance_min']:.0%} of the model's reliance, or an "
        f"alert rate moving by more than {limits['se_multiplier']} standard errors.",
        f"Decision, frozen before any label was read: {decision['decision']}. Drifted features: "
        f"{', '.join(decision['drifted_features'])}, carrying {decision['reliance_of_drifted']:.1%} of the reliance.",
        f"Labels of the second site, read once: F1 {check['f1']:.3f} (95% interval {lo:.3f} to {hi:.3f}) against "
        f"{check['reference_f1']} confirmed by SENSOR-002; recall {check['recall']:.3f}, precision "
        f"{check['precision']:.3f}. The decision {'holds' if check['decision_holds'] else 'is rejected'}.",
        "Limits of the study: synthetic data, one deployed model, one CV seed, one detector, 200 devices of one new "
        "site; the label check is a single batch."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-005 drift study report",
                 [pe.Section("Findings", text, [png])])
    print("Chart and report written.")


def decide(control, second, table, rates):
    """The retrain rule, with the limits of configs/sensor_study.json. alarm: the control stays within se_multiplier
    standard errors of 0.5 (so the check is fair), and the second site reaches auc_min with its lower bound (mean -
    se_multiplier SE) above 0.5. relevant: the drifted features carry at least reliance_min of the model's reliance.
    moved: the alert rate moves by more than se_multiplier standard errors. Retrain if (alarm and relevant) or moved;
    keep otherwise. No label of the second site is used."""
    m = limits["se_multiplier"]
    alarm = bool(abs(control.auc - 0.5) <= m * control.se and second.auc >= limits["auc_min"]
                 and second.auc - m * second.se > 0.5)
    relevant = bool(table.reliance[table.drifted].sum() >= limits["reliance_min"])
    moved = bool(abs(rates["new"] - rates["old"]) > m * rates["se"])
    decision = "retrain" if (alarm and relevant) or moved else "keep"
    print(f"Rule: alarm {alarm}, relevant {relevant}, moved {moved}. Decision: {decision}.")
    return decision


def finish(signals, table, rates, decision):
    """End of the study, in this order: freeze the decision (drift table and decision file) before any label of the
    second site is read, then read the labels once (label_check), then write the chart and the report."""
    frozen = freeze(signals, table, rates, decision)
    write_report(signals, table, rates, frozen, label_check(frozen))


# --------------------------------------------------------------------------- #
# The study (written during the recording)
# --------------------------------------------------------------------------- #

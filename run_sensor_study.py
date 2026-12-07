"""SENSOR-001 study script, prepared before the recording.

It loads the 300 development devices, scores the candidate pool with the framework's
cross-validation (src/model_evaluation.py), runs the framework's adaptive search, and writes
the comparison table and the selected configuration. Two helpers are ready for the end of
the study: a single test on the 100 reserved devices, and the chart and report.

Run from the project root:  python run_sensor_study.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import bootstrap as bs, device_data as dd, experiment_tracking as et, model_evaluation as me
from src import model_training as mt, optimization as op, pdf_export as pe, visualization as vz
from src.data_processing import Task

cfg = dd.load_study_config()
e, out = cfg["experiment"], dd.ensure_output_dirs(cfg)
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups
k, seed, cache = e["cv_folds"], e["cv_seed"], out["root"] / "cache"
pool = mt.build_candidate_pool(e["candidate_pool_size"], e["candidate_pool_seed"])
enc = np.vstack([mt.encode_config(c) for c in pool])


def select(bench, c=0.0):
    """Adaptive search over the pool. A candidate replaces the incumbent only if its mean F1
    is higher by more than c standard errors of the incumbent's fold scores."""
    t = op.run_search(op.CONVENTIONAL_SURROGATE, bench, enc, e["budget_evaluations"], e["search_seed"])
    se, best = bench.f1_std.iloc[t.pool_index].to_numpy() / np.sqrt(k), 0
    for i in range(1, len(t)):
        if t.f1_mean[i] > t.f1_mean[best] + c * se[best]:
            best = i
    return int(t.pool_index[best])


def overlap(cv, groups):
    """Share of validation rows whose device also has rows in the training folds made by `cv`."""
    return float(np.mean([np.isin(groups.iloc[te], groups.iloc[tr]).mean() for tr, te in cv.split(X, y)]))


def single_test(config):
    """Fit the frozen configuration on the development devices and score the reserved devices once,
    with a 95% interval from a bootstrap of whole devices. The result is stored: later runs reuse it
    and never open the reserved devices again."""
    stored = out["root"] / "test_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "selected_config.json").read_text())["selected"]
        test = dd.load_reserved_test(cfg, acknowledge_final_evaluation=mt.config_id(frozen) == mt.config_id(config))
        m, model = me.held_out_evaluation(config, Task("dev", "dev", X, y, "dev"), test.X, test.y, seed)
        p = model.predict(test.X)
        boot = [f1_score(test.y.iloc[i], p[i])
                for i in bs.group_bootstrap_indices(test.groups, e["n_bootstrap"], e["bootstrap_seed"])]
        et.save_joblib_atomic({"pipeline": model, "config": config}, out["models"] / "model.joblib")
        et.write_json_atomic({"config": config, "f1": m["f1"], "ci95": np.percentile(boot, [2.5, 97.5])}, stored)
    r = json.loads(stored.read_text())
    print(f"Test F1 on 100 new devices: {r['f1']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
    return r["f1"], r["ci95"][0], r["ci95"][1]


def write_report(diag, bench, old, new, test, note):
    """Chart and PDF report. `bench` holds, per configuration, f1_mean (row folds),
    device_f1 (device folds) and bias; `test` is (F1, low, high) from single_test."""
    f1, lo, hi = test
    png = vz.plot_scatter_and_bars(bench.f1_mean, bench.device_f1, ["row CV", "device CV", "test"],
                                   [bench.f1_mean[new], bench.device_f1[new], f1], 2, lo, hi,
                                   out["figures"] / "bias_and_test.png", ("All configurations", "Selected model"),
                                   ("Row CV F1", "Device CV F1", "F1"))
    text = "\n".join([
        f"ICC of the target {diag['icc_target']:.2f}, of the features {diag['icc_features']:.2f}; "
        f"{diag['overlap']:.0%} of validation rows had their device in training.",
        f"Row CV overstated F1 by {bench.bias.mean():.3f} on average; "
        f"{(bench.bias > 0).sum()} of {len(bench)} configurations were overstated.",
        f"Old pick {bench.family[old]}: {bench.f1_mean[old]:.3f} by rows, {bench.device_f1[old]:.3f} by devices.",
        f"New pick {bench.family[new]}: {bench.f1_mean[new]:.3f} by rows, {bench.device_f1[new]:.3f} by devices.",
        f"Test F1 on 100 new devices: {f1:.3f}, 95% interval [{lo:.3f}, {hi:.3f}].",
        f"Interpretation: {note}",
        "Limits: synthetic data, one search seed, F1 at the default threshold, only 100 test devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-001 study report", [pe.Section("Findings", text, [png])])
    print("Chart and report written.")


bench = me.evaluate_pool(Task("dev", "dev", X, y, "dev"), pool, k, seed, cache)
new = select(bench)
print(bench.loc[[new], ["family", "f1_mean"]])
et.write_csv_atomic(bench, out["root"] / "comparison.csv")
et.write_json_atomic({**e, "cv": "StratifiedKFold on rows", "selected": pool[new]},
                     out["root"] / "selected_config.json")

"""SENSOR-003 promotion study (re-recording, v12). Prepared before the recording: data, generic tools, report.

The framework's search (run_search in src/optimization.py) promotes every new maximum of the mean CV F1. The study
itself is written during the recording, at the end of this file: the nested estimate, the comparison of the rules,
promote() in src/optimization.py, the decision rule, and the calls that freeze, confirm once and report.
Run from the project root: python run_promotion_study.py
"""
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from threadpoolctl import threadpool_limits

from src import bootstrap as bs, device_data as dd, experiment_tracking as et, model_training as mt
from src import optimization as op, pdf_export as pe, visualization as vz
from src.data_processing import FrameworkError

START = time.perf_counter()
pd.set_option("display.width", 140)
cfg = dd.load_study_config()
e, prom, out = cfg["experiment"], cfg["promotion"], dd.ensure_output_dirs(cfg, "promotion_study")
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups                                 # the 300 development devices, 5 rows each
k_folds, seed, budget = e["cv_folds"], e["cv_seed"], e["budget_evaluations"]  # SENSOR-001 folds; 20 evaluations
SEEDS = range(prom["search_seeds"])                                # 10 search seeds
pool = mt.build_candidate_pool(e["candidate_pool_size"], e["candidate_pool_seed"])  # the 60 configurations
enc = np.vstack([mt.encode_config(c) for c in pool])
previous = Path("results/sensor_001")                              # SENSOR-001 final outputs 2 and 3
cache = out["root"].parent / "cache" / "promotion_study"
cache.mkdir(parents=True, exist_ok=True)
COLUMNS = ["promotions", "promise", "nested_f1", "optimism", "gain", "gain_se"]
FITTED = {}


def name(k):
    """Name of a rule: None is the loop's current rule, a number k is a margin of k standard errors."""
    return "old rule" if k is None else f"k = {k}"


def device_folds(Xs, ys, gs, n, s):
    """Stratified folds by device, checked: no device may have rows on both sides of a split."""
    splits = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=s).split(Xs, ys, gs))
    for f, (tr, te) in enumerate(splits):
        if np.intersect1d(gs.iloc[tr], gs.iloc[te]).size:
            raise FrameworkError(f"Fold {f}: a device is in both the training and the validation fold.")
    return splits


def fold_scores(Xs, ys, gs):
    """F1 of the 60 configurations on each SENSOR-001 device fold of these devices: shape (60, 5). Cached."""
    key = hashlib.sha256("".join(gs).encode() + str((k_folds, seed, len(pool))).encode()).hexdigest()[:12]
    path = cache / f"folds_{key}.npy"
    if path.is_file():
        return np.load(path)
    Xs, ys, gs = Xs.reset_index(drop=True), ys.reset_index(drop=True), gs.reset_index(drop=True)
    splits, scorer = device_folds(Xs, ys, gs, k_folds, seed), {"f1": make_scorer(f1_score, zero_division=0)}

    def one(config):
        with threadpool_limits(limits=1):
            return cross_validate(mt.build_pipeline(config, seed), Xs, ys, cv=splits, scoring=scorer, n_jobs=1,
                                  error_score="raise")["test_f1"]

    scores = np.array(Parallel(n_jobs=e["n_jobs"])(delayed(one)(c) for c in pool))
    np.save(path, scores)
    return scores


def scores_on(rows):
    """fold_scores of the development devices of these rows only."""
    return fold_scores(X.iloc[rows], y.iloc[rows], g.iloc[rows])


def check(folds):
    """Print the largest difference with the SENSOR-001 device F1 (input 2); return the fold scores."""
    old = pd.read_csv(previous / "comparison.csv").set_index("config_id")["device_f1"]
    diff = np.abs(folds.mean(axis=1) - old.loc[[mt.config_id(c) for c in pool]].to_numpy()).max()
    print(f"Fold scores: {folds.shape[0]} configurations x {folds.shape[1]} device folds. Largest difference with "
          f"the SENSOR-001 device F1: {diff:.6f}")
    return folds


def search(folds, s):
    """One run of the framework's search (run_search, 20 evaluations, search seed s) on these fold scores."""
    table = pd.DataFrame({"pool_index": np.arange(len(pool)), "config_id": [mt.config_id(c) for c in pool],
                          "family": [c["family"] for c in pool], "f1_mean": folds.mean(axis=1),
                          "roc_auc_mean": np.nan, "fit_time_s": 0.0})
    return op.run_search(op.CONVENTIONAL_SURROGATE, table, enc, budget, s)


def current_rule(trace, scores, k=None):
    """The loop's current rule, as run_search applies it: the steps where best_so_far goes up (step 0 included)."""
    best = trace["best_so_far"].to_numpy()
    return [0] + [i for i in range(1, len(best)) if best[i] > best[i - 1]]


def outer_f1(j, tr, te):
    """Fit configuration j on the rows tr and return its F1 on the rows te (other devices)."""
    key = (int(j), int(te[0]), len(te))
    if key not in FITTED:
        model = mt.build_pipeline(pool[j], seed).fit(X.iloc[tr], y.iloc[tr])
        FITTED[key] = f1_score(y.iloc[te], model.predict(X.iloc[te]), zero_division=0)
    return FITTED[key]


def by_group(rows):
    """Rows (outer group, promise, delivered) -> the mean promise and delivered F1 of each outer group."""
    return pd.DataFrame(list(rows), columns=["outer", "promise", "delivered"]).groupby("outer").mean()


def show(rows):
    """Rows {k: [values in COLUMNS]} -> table indexed by k, printed with the names of the rules."""
    table = pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS)
    print(table.rename(index=name).round(4), "\n")
    return table


def freeze(folds, table, rule, k):
    """Before any new device is read: write the search history of each rule (CSV) and the decision (JSON)."""
    k, rows = int(k), []
    for m in table.index:
        for s in SEEDS:
            trace = search(folds, s)
            steps, inc = rule(trace, folds, m), 0
            for i, r in trace.iterrows():
                inc = i if i in steps else inc
                j = int(trace.pool_index[inc])
                folds_i = {f"f1_fold{f + 1}": v for f, v in enumerate(folds[int(r.pool_index)])}
                rows.append({"rule": name(m), "seed": s, "step": i + 1, "pool_index": int(r.pool_index),
                             "family": r.family, **folds_i, "f1_mean": r.f1_mean, "promoted": i in steps[1:],
                             "incumbent": j, "incumbent_f1": folds[j].mean(), "nested_f1": table.loc[m, "nested_f1"]})
    trace = search(folds, e["search_seed"])
    j = int(trace.pool_index[rule(trace, folds, k)[-1]])
    old = int(trace.pool_index[current_rule(trace, folds)[-1]])
    sensor_001 = json.loads((previous / "selected_config.json").read_text())["selected"]
    decision = {"rule": name(k), "k": k, "decision_rule": "smallest k with a paired nested gain above 2 SE",
                "config": pool[j], "config_id": mt.config_id(pool[j]), "family": pool[j]["family"],
                "loop_promise_f1": round(float(folds[j].mean()), 4),
                "nested_f1": round(float(table.loc[k, "nested_f1"]), 4),
                "optimism": round(float(table.loc[k, "optimism"]), 4), "same_config_as_old_rule": j == old,
                "same_config_as_sensor_001": mt.config_id(pool[j]) == mt.config_id(sensor_001),
                "new_devices": prom["new_devices_section"],
                "new_devices_read": (out["root"] / "fresh_result.json").is_file(),
                "cv": "StratifiedGroupKFold on device_id (inner: SENSOR-001 folds; outer: nested estimate)",
                "comparison": table.rename(index=name).round(4).reset_index(names="rule").to_dict(orient="records")}
    et.write_csv_atomic(pd.DataFrame(rows), out["root"] / "promotion_history.csv")
    et.write_json_atomic(decision, out["root"] / "promotion_decision.json")
    print(f"Frozen: rule {decision['rule']}, {decision['family']} ({decision['config_id']}), loop promise "
          f"{decision['loop_promise_f1']:.3f}, nested F1 {decision['nested_f1']:.3f}; same configuration as the old "
          f"rule: {decision['same_config_as_old_rule']}. No new device has been read.")
    return decision


def fresh_test(decision):
    """Score the 200 new devices once (95% interval from a bootstrap of whole devices); the result is stored."""
    stored = out["root"] / "fresh_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "promotion_decision.json").read_text())
        new = dd.load_fresh_devices(cfg, acknowledge_final_evaluation=frozen["config_id"] == decision["config_id"]
                                    and not frozen["new_devices_read"], section=prom["new_devices_section"])
        model = mt.build_pipeline(decision["config"], seed).fit(X, y)
        pred = model.predict(new.X)
        boot = [f1_score(new.y.iloc[i], pred[i])
                for i in bs.group_bootstrap_indices(new.groups, e["n_bootstrap"], e["bootstrap_seed"])]
        et.save_joblib_atomic({"pipeline": model, "config": decision["config"], "rule": decision["rule"]},
                              out["models"] / "model.joblib")
        et.write_json_atomic({"f1": f1_score(new.y, pred), "ci95": np.percentile(boot, [2.5, 97.5]),
                              "section": prom["new_devices_section"]}, stored)
        frozen["new_devices_read"] = True
        et.write_json_atomic(frozen, out["root"] / "promotion_decision.json")
    r = json.loads(stored.read_text())
    (lo, hi), promise = r["ci95"], decision["nested_f1"]
    where = "inside" if lo <= promise <= hi else ("below" if promise < lo else "above")
    print(f"200 new devices, read once: F1 {r['f1']:.3f}, 95% interval [{lo:.3f}, {hi:.3f}]. Promised: "
          f"{promise:.3f} (nested), {decision['loop_promise_f1']:.3f} (the loop). The nested promise is {where} the "
          f"interval; difference F1 - nested promise {r['f1'] - promise:+.3f}.")
    return r


def write_report(table, decision, fresh):
    """Chart (promise vs nested F1 per rule; promises vs new devices) and PDF report."""
    h, t = pd.read_csv(out["root"] / "promotion_history.csv"), table.rename(index=name)
    rules, (lo, hi) = list(dict.fromkeys(h.rule)), fresh["ci95"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for c, rule in enumerate(rules):
        curve = h[h.rule == rule].groupby("step").incumbent_f1.mean()
        left.plot(curve.index, curve.to_numpy(), color=vz.CATEGORICAL[c], label=f"{rule}: incumbent (inner CV)")
        left.axhline(t.loc[rule, "nested_f1"], color=vz.CATEGORICAL[c], linestyle="--", linewidth=1,
                     label=f"{rule}: nested F1")
    left.set_xticks([1, 5, 10, 15, budget])
    left.legend(frameon=False, fontsize=7, loc="lower right")
    vz._style(left, "Promised by the loop vs delivered (nested)", "Search step", "F1")
    values = [decision["loop_promise_f1"], decision["nested_f1"], fresh["f1"]]
    color = vz.CATEGORICAL[rules.index(decision["rule"])] if decision["rule"] in rules else vz.TEXT
    right.bar(range(3), values, width=0.6, color=["#9aa0a6", color, "#3c4043"])
    right.errorbar(2, fresh["f1"], yerr=[[fresh["f1"] - lo], [hi - fresh["f1"]]], color=vz.TEXT, capsize=4)
    right.set_xticks(range(3), ["loop promise\n(inner CV)", f"nested F1\n({decision['rule']})", "200 new devices"])
    right.set_ylim(min(values + [lo]) - 0.05, max(values + [hi]) + 0.03)
    vz._style(right, f"Kept configuration ({decision['family']})", "", "F1")
    fig.tight_layout()
    png = out["figures"] / "promotion.png"
    fig.savefig(png)
    plt.close(fig)
    lines = [f"{rule}: {r.promotions:.1f} promotions per search run, inner promise {r.promise:.3f}, nested F1 "
             f"{r.nested_f1:.3f}, optimism {r.optimism:.3f}, paired nested gain over the old rule {r.gain:+.4f} "
             f"(standard error {r.gain_se:.4f})" for rule, r in t.iterrows()]
    text = "\n".join([*lines,
        f"Decision rule: {decision['decision_rule']}. Decision, frozen before any new device was read: rule "
        f"{decision['rule']}; kept configuration {decision['family']} ({decision['config_id']}); loop promise "
        f"{decision['loop_promise_f1']:.3f}, nested F1 {decision['nested_f1']:.3f}. Same configuration as the old "
        f"rule: {decision['same_config_as_old_rule']}; as SENSOR-001: {decision['same_config_as_sensor_001']}.",
        f"200 new devices ({fresh['section']}), read once: F1 {fresh['f1']:.3f}, 95% interval [{lo:.3f}, {hi:.3f}] "
        f"from a bootstrap of whole devices, against {decision['nested_f1']:.3f} promised by the nested estimate and "
        f"{decision['loop_promise_f1']:.3f} by the loop.",
        f"Limits: synthetic data, {len(SEEDS)} search seeds, 5 outer folds of 60 devices, one pool of 60 "
        f"configurations, F1 at the default threshold, one batch of 200 new devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-003 promotion study report",
                 [pe.Section("Findings", text, [png])])
    print(f"Chart and report written ({time.perf_counter() - START:.0f} s since the start of this run).")


# --------------------------------------------------------------------------- #
# The study (written during the recording)
# --------------------------------------------------------------------------- #


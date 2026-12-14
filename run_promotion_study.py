"""SENSOR-003 promotion study script, prepared before the recording.

It continues SENSOR-001. The framework's adaptive search (run_search in src/optimization.py) keeps as its
incumbent the configuration with the highest mean cross-validated F1 seen so far, and every new maximum is a
promotion. This script scores the 60 configurations fold by fold on the SENSOR-001 device folds, replays the
search over several search seeds, and measures with a nested estimate (outer folds by device) how much the
incumbent's score promises more than the procedure delivers. The helpers are ready for the study: the fold
scores and their check against the SENSOR-001 comparison, the search history under a rule, the comparison of
rules, the files that freeze the decision, one confirmation on 200 new devices, and the chart and report.
The promotion rule itself is written in src/optimization.py during the study.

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
pd.set_option("display.max_columns", 20)
cfg = dd.load_study_config()
e, p, out = cfg["experiment"], cfg["promotion"], dd.ensure_output_dirs(cfg, "promotion_study")
dev = dd.load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups
k_folds, seed, budget, SEEDS = e["cv_folds"], e["cv_seed"], e["budget_evaluations"], range(p["search_seeds"])
pool = mt.build_candidate_pool(e["candidate_pool_size"], e["candidate_pool_seed"])
enc = np.vstack([mt.encode_config(c) for c in pool])
families = np.array([c["family"] for c in pool])
previous = Path("results/sensor_001")
cache = out["root"].parent / "cache" / "promotion_study"
cache.mkdir(parents=True, exist_ok=True)
NAMES = {None: "old rule"}
LAST = {}  # the last comparison: its rules and search histories, for freeze and write_report


def name(k):
    return NAMES.get(k, f"k = {k}")


def device_folds(Xs, ys, gs, n, s):
    """Stratified folds by device, checked: no device may have rows on both sides of a split."""
    splits = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=s).split(Xs, ys, gs))
    for f, (tr, te) in enumerate(splits):
        if np.intersect1d(gs.iloc[tr], gs.iloc[te]).size:
            raise FrameworkError(f"Fold {f}: a device is in both the training and the validation fold.")
    return splits


def fold_scores(Xs, ys, gs, label):
    """F1 of every pool configuration on each device fold (the SENSOR-001 folds: cv_folds, cv_seed), as an array
    of shape (configurations, folds). Cached by the exact devices, so a second run reuses it."""
    key = hashlib.sha256("".join(gs).encode() + str((label, k_folds, seed, len(pool))).encode()).hexdigest()[:12]
    path = cache / f"folds_{label}_{key}.npy"
    if path.is_file():
        return np.load(path)
    Xs, ys, gs = Xs.reset_index(drop=True), ys.reset_index(drop=True), gs.reset_index(drop=True)
    splits = device_folds(Xs, ys, gs, k_folds, seed)
    scorer = {"f1": make_scorer(f1_score, zero_division=0)}

    def one(config):
        with threadpool_limits(limits=1):
            return cross_validate(mt.build_pipeline(config, seed), Xs, ys, cv=splits, scoring=scorer, n_jobs=1,
                                  error_score="raise")["test_f1"]

    folds = np.array(Parallel(n_jobs=e["n_jobs"])(delayed(one)(c) for c in pool))
    np.save(path, folds)
    return folds


def check(folds):
    """The mean of the fold scores must reproduce the device-level F1 of the SENSOR-001 comparison (input 2)."""
    old = pd.read_csv(previous / "comparison.csv").set_index("config_id")["device_f1"]
    diff = np.abs(folds.mean(axis=1) - old.loc[[mt.config_id(c) for c in pool]].to_numpy()).max()
    print(f"Fold scores: {folds.shape[0]} configurations x {folds.shape[1]} device folds. Largest difference with "
          f"the SENSOR-001 device F1: {diff:.6f}")
    return diff


def benchmark(folds):
    """The table run_search reads: one row per configuration, its mean F1 over the folds."""
    return pd.DataFrame({"pool_index": np.arange(len(pool)), "config_id": [mt.config_id(c) for c in pool],
                         "family": families, "f1_mean": folds.mean(axis=1), "roc_auc_mean": np.nan,
                         "fit_time_s": 0.0})


def steps(trace, folds, k):
    """Steps at which the loop has a new incumbent (step 0 is the first evaluation). k=None: the framework's
    current rule, a new maximum of the mean F1 (best_so_far in run_search). A number: op.promote(trace, folds, k)."""
    if k is None:
        best = trace["best_so_far"].to_numpy()
        return [0] + [i for i in range(1, len(trace)) if best[i] > best[i - 1]]
    return op.promote(trace, folds, k)


def history(folds, k):
    """Replay the search on the 300 devices for every search seed, under rule k: one row per evaluation."""
    rows = []
    for s in SEEDS:
        trace = op.run_search(op.CONVENTIONAL_SURROGATE, benchmark(folds), enc, budget, s)
        kept = steps(trace, folds, k)
        incumbent = 0
        for i, r in trace.iterrows():
            if i in kept:
                incumbent = i
            j = int(trace.pool_index[incumbent])
            rows.append({"rule": name(k), "seed": s, "step": i + 1, "pool_index": int(r.pool_index),
                         "family": r.family, **{f"f1_fold{f + 1}": folds[int(r.pool_index), f] for f in range(k_folds)},
                         "f1_mean": r.f1_mean, "promoted": i in kept[1:], "incumbent": j,
                         "incumbent_f1": folds[j].mean()})
    return pd.DataFrame(rows)


def nested(k):
    """Nested estimate of the whole procedure under rule k: for each outer fold of devices and each search seed,
    the search runs on the inner device folds of the outer training devices only, the incumbent it keeps is fitted
    on those devices and scored on the outer devices, which the search never saw."""
    rows, fitted = [], {}
    for o, (tr, te) in enumerate(device_folds(X, y, g, p["outer_folds"], p["outer_cv_seed"])):
        inner = fold_scores(X.iloc[tr], y.iloc[tr], g.iloc[tr], f"outer{o}")
        for s in SEEDS:
            trace = op.run_search(op.CONVENTIONAL_SURROGATE, benchmark(inner), enc, budget, s)
            j = int(trace.pool_index[steps(trace, inner, k)[-1]])
            if (o, j) not in fitted:
                model = mt.build_pipeline(pool[j], seed).fit(X.iloc[tr], y.iloc[tr])
                fitted[o, j] = f1_score(y.iloc[te], model.predict(X.iloc[te]), zero_division=0)
            rows.append({"outer": o, "seed": s, "inner_f1": inner[j].mean(), "outer_f1": fitted[o, j]})
    return pd.DataFrame(rows)


def compare(folds, rules):
    """One row per rule: promotions per search run, the F1 the loop promises for its incumbent (inner CV on the 300
    devices), the nested F1 (what the procedure delivers on devices it never saw), the optimism (inner minus outer
    F1 inside the nested estimate), and the paired nested gain over the old rule, fold by fold, with its standard
    error."""
    rows, by_fold, histories = {}, {}, []
    for k in rules:
        h, n = history(folds, k), nested(k)
        histories.append(h)
        last = h[h.step == budget]
        by_fold[k] = n.groupby("outer").outer_f1.mean()
        rows[name(k)] = {"promotions": h.promoted.sum() / len(SEEDS), "promised_f1": last.incumbent_f1.mean(),
                         "nested_f1": n.outer_f1.mean(), "optimism": (n.inner_f1 - n.outer_f1).mean()}
        if None in by_fold:
            d = by_fold[k] - by_fold[None]
            rows[name(k)].update({"gain_vs_old": d.mean(), "gain_se": d.std(ddof=1) / np.sqrt(len(d))})
    LAST.update(rules=list(rules), history=pd.concat(histories, ignore_index=True))
    table = pd.DataFrame(rows).T.round(4)
    table.index.name = "rule"
    print(f"{len(rules)} rule(s) compared, {time.perf_counter() - START:.0f} s since the start of this run.")
    return table


def freeze(folds, table, k):
    """Write the search history (CSV) and the decision (JSON) before any new device is read: rule k, the
    configuration it keeps on the 300 devices (configured search seed), the F1 the loop promises for it and the
    nested F1 of the rule. fresh_test only opens the new devices for this frozen decision."""
    h = LAST["history"].merge(table[["nested_f1"]], left_on="rule", right_index=True)
    trace = op.run_search(op.CONVENTIONAL_SURROGATE, benchmark(folds), enc, budget, e["search_seed"])
    j = int(trace.pool_index[steps(trace, folds, k)[-1]])
    sensor_001 = json.loads((previous / "selected_config.json").read_text())["selected"]
    decision = {"rule": name(k), "k": k, "config": pool[j], "config_id": mt.config_id(pool[j]),
                "family": pool[j]["family"], "loop_promise_f1": round(float(folds[j].mean()), 4),
                "nested_f1": float(table.loc[name(k), "nested_f1"]), "optimism": float(table.loc[name(k), "optimism"]),
                "same_config_as_sensor_001": mt.config_id(pool[j]) == mt.config_id(sensor_001),
                "cv": "StratifiedGroupKFold on device_id (inner: SENSOR-001 folds; outer: nested estimate)",
                "comparison": table.reset_index().to_dict(orient="records")}
    et.write_csv_atomic(h, out["root"] / "promotion_history.csv")
    et.write_json_atomic(decision, out["root"] / "promotion_decision.json")
    print(f"Frozen: rule {decision['rule']}, {decision['family']} ({decision['config_id']}), loop promise "
          f"{decision['loop_promise_f1']:.3f}, nested F1 {decision['nested_f1']:.3f}, same configuration as "
          f"SENSOR-001: {decision['same_config_as_sensor_001']}")
    return decision


def fresh_test(decision):
    """Fit the frozen configuration on the 300 development devices and score the 200 new devices of the second
    batch once, with a 95% interval from a bootstrap of whole devices. The result is stored: later runs reuse it
    and never open the new devices again."""
    stored = out["root"] / "fresh_result.json"
    if not stored.is_file():
        frozen = json.loads((out["root"] / "promotion_decision.json").read_text())
        new = dd.load_fresh_devices(cfg, acknowledge_final_evaluation=frozen["config_id"] == decision["config_id"],
                                    section="fresh_devices_2")
        model = mt.build_pipeline(decision["config"], seed).fit(X, y)
        pred = model.predict(new.X)
        boot = [f1_score(new.y.iloc[i], pred[i]) for i in bs.group_bootstrap_indices(new.groups, e["n_bootstrap"],
                                                                                     e["bootstrap_seed"])]
        et.save_joblib_atomic({"pipeline": model, "config": decision["config"], "rule": decision["rule"]},
                              out["models"] / "model.joblib")
        et.write_json_atomic({"f1": f1_score(new.y, pred), "ci95": np.percentile(boot, [2.5, 97.5])}, stored)
    r = json.loads(stored.read_text())
    print(f"200 new devices: F1 {r['f1']:.3f}, 95% interval [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]; promised: "
          f"{decision['nested_f1']:.3f} (nested), {decision['loop_promise_f1']:.3f} (the loop)")
    return r


def write_report(table, decision, fresh, note):
    """Chart and PDF report: the incumbent's inner F1 step by step (mean over search seeds) against the nested F1 of
    each rule, then the two promises against the F1 confirmed on the new devices."""
    h = LAST["history"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for c, k in enumerate(LAST["rules"]):
        curve = h[h.rule == name(k)].groupby("step").incumbent_f1.mean()
        left.plot(curve.index, curve.to_numpy(), color=vz.CATEGORICAL[c], label=f"{name(k)}: incumbent (inner CV)")
        left.axhline(table.loc[name(k), "nested_f1"], color=vz.CATEGORICAL[c], linestyle="--", linewidth=1,
                     label=f"{name(k)}: nested F1")
    left.set_xticks([1, 5, 10, 15, budget])
    left.legend(frameon=False, fontsize=7, loc="lower right")
    vz._style(left, "Promised by the loop vs delivered (nested)", "Search step", "F1")
    lo, hi = fresh["ci95"]
    values = [decision["loop_promise_f1"], decision["nested_f1"], fresh["f1"]]
    rule_color = vz.CATEGORICAL[LAST["rules"].index(decision["k"])] if decision["k"] in LAST["rules"] else vz.TEXT
    right.bar(range(3), values, width=0.6, color=["#9aa0a6", rule_color, "#3c4043"])
    right.errorbar(2, fresh["f1"], yerr=[[fresh["f1"] - lo], [hi - fresh["f1"]]], color=vz.TEXT, capsize=4)
    right.set_xticks(range(3), ["loop promise\n(inner CV)", f"nested F1\n({decision['rule']})", "200 new devices"])
    right.set_ylim(min(values + [lo]) - 0.05, max(values + [hi]) + 0.03)
    vz._style(right, f"Kept configuration ({decision['family']})", "", "F1")
    fig.tight_layout()
    png = out["figures"] / "promotion.png"
    fig.savefig(png)
    plt.close(fig)
    rows = [f"{r}: {t.promotions:.1f} promotions per run, loop promise {t.promised_f1:.3f}, nested F1 "
            f"{t.nested_f1:.3f}, optimism {t.optimism:.3f}" + (f", gain over the old rule {t.gain_vs_old:.4f} "
                                                              f"(SE {t.gain_se:.4f})" if "gain_vs_old" in t else "")
            for r, t in table.iterrows()]
    text = "\n".join([*rows,
        f"Decision: rule {decision['rule']}; kept configuration {decision['family']} ({decision['config_id']}), "
        f"same as SENSOR-001: {decision['same_config_as_sensor_001']}.",
        f"200 new devices (second batch): F1 {fresh['f1']:.3f}, 95% interval [{lo:.3f}, {hi:.3f}], against "
        f"{decision['nested_f1']:.3f} promised by the nested estimate and {decision['loop_promise_f1']:.3f} by the loop.",
        f"Interpretation: {note}",
        f"Limits: synthetic data, {len(SEEDS)} search seeds, {p['outer_folds']} outer folds of 60 devices, one pool of "
        f"60 configurations, F1 at the default threshold, 200 new devices."])
    pe.write_pdf(out["reports"] / "report.pdf", "SENSOR-003 promotion study report",
                 [pe.Section("Findings", text, [png])])
    print("Chart and report written.")



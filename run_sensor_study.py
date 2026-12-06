import numpy as np
from sklearn.metrics import f1_score

from src.bootstrap import group_bootstrap_indices
from src.data_processing import Task
from src.device_data import ensure_output_dirs, load_development, load_reserved_test,load_study_config
from src.experiment_tracking import save_joblib_atomic, write_csv_atomic,write_json_atomic
from src.model_evaluation import evaluate_pool,held_out_evaluation, make_cv
from src.model_training import  build_candidate_pool,encode_config
from src.optimization import CONVENTIONAL_SURROGATE, run_search
from src.pdf_export import Section, write_pdf
from src.visualization import plot_scatter_and_bars

cfg = load_study_config()
out,   dev = ensure_output_dirs(cfg), load_development(cfg)
X , y , g = dev.X, dev.y, dev.groups

#Task 2: dependence within devices, ovelap of row-level folds
def icc (v, g, k = 5):
    b,w = k* v.groupby(g).mean().var(), v.groupby(g).var().mean()
    return (b - w)/(b + (k-1)*w)

overlap = np.mean([np.isin(g.iloc[te], g.iloc[tr]).mean()
                                  for tr, te in make_cv(5, 42).split(X, y)])
print(f"ICC target {icc(y, g):.3f}, features {np.mean([icc(X[c], g) for c in X]):.3f}, overlap {overlap:.3f}")


#Task 4 : same search and budget, row-level vs device level signal

pool = build_candidate_pool(60, 7)
enc = np.vstack([encode_config(c) for c in pool])
row = evaluate_pool(Task("row_cv", "target", X, y, "dev"), pool, 5, 42, out["root"]/"cache")
grp = evaluate_pool(Task("device_cv", "target", X, y, "dev", g), pool, 5, 42, out["root"]/"cache")
t_row, t_grp = run_search(CONVENTIONAL_SURROGATE, row, enc, 20, 0), run_search(CONVENTIONAL_SURROGATE,grp, enc, 20, 0)

old , new = t_row.pool_index[t_row.f1_mean.idxmax()], t_grp.pool_index[0]
for p in t_grp.pool_index[1:]:
    if grp.f1_mean[p]- grp.f1_mean[new] > np.hypot(grp.f1_std[p], grp.f1_std[new])/np.sqrt(5):
        new = p
res = row[["pool_index", "family"]].assign(f1_row = row.f1_mean, f1_device=grp.f1_mean, bias=row.f1_mean -grp.f1_mean)

write_csv_atomic(res, out["root"]/ "comparative_results.csv")
write_json_atomic({"cv": "StratifiedGroupKFold by device", "budget": 20, "margin": "1 SE", "model": pool[new]},
                  out["root"] / "corrected_config.json")


# one test on the 100 reserced devices, boostrap over whole devices

test = load_reserved_test(cfg, acknowledge_final_evaluation= True)
m, model = held_out_evaluation(pool[new], Task("dev", "target", X, y, "dev" ), test.X, test.y, 42)
pred = model.predict(test.X)

boot = [f1_score(test.y.iloc[i], pred[i]) for i in group_bootstrap_indices(test.groups, 2000, 11)]
lo, hi = np.percentile(boot, [2.5, 97.5])
save_joblib_atomic(model, out['models']/ "selected_pipeline.joblib")

# Task 6 Chart and short report
f1 = [row.f1_mean[old], grp.f1_mean[old], grp.f1_mean[new],m["f1"]]
png = plot_scatter_and_bars(grp.f1_mean, row.f1_mean, ["old row", "old device", "new device", "new test"],
                            f1, 3, lo, hi, out["figures"] / "bias_and_test.png", ("Row vs device CV F1", "Picks and test F1"),
                            ("device CV F1", "row CV F1 ", "F1"))

text = (f"Mean bias {res.bias.mean():.3f}. Old pick {pool[old]["family"]}: {f1[0]:.3f} -> {f1[1]:.3f} under device CV. "
        f"New pick {pool[new]["family"]}: {f1[2]:.3f}, test {f1[3]:.3f} [{lo:.3f}, {hi:.3f}]. Synthetic data, one seed.")

print(text)
write_pdf(out["reports"]/ "technical.pdf", "sensor technical report", [Section("Results", text, [png])])

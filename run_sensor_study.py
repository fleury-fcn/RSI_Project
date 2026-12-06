import numpy as np

from sklearn.metrics import  f1_score
from src.bootstrap import group_bootstrap_indices
from src.data_processing import Task
from src.device_data import ensure_output_dirs, load_development, load_reserved_test,load_study_config
from src.experiment_tracking import save_joblib_atomic, write_json_atomic,write_csv_atomic
from src.model_evaluation import evaluate_pool, held_out_evaluation,make_cv
from src.model_training import build_candidate_pool, encode_config
from src.optimization import  run_search, CONVENTIONAL_SURROGATE
from src.pdf_export import Section, write_pdf
from src.visualization import plot_scatter_and_bars

cfg = load_study_config()
out, dev =ensure_output_dirs(cfg),load_development(cfg)
X, y, g = dev.X, dev.y, dev.groups

# Task 2: dependence within devices, overlap of row-level folds

def icc (v, g, k=5):
    b,w = k * v.groupby(g).mean().var(), v.groupby(g).var().mean()
    return (b - w)/ (b+(k-1)*w)

overlap = np.mean([np.isin(g.iloc[te], g.iloc[tr]).mean() for tr,te in make_cv(5,42).split(X, y)])
print(f"ICC target {icc(y, g):.3f}, features {np.mean([icc(X[c], g) for c in X]):.3f}, overlap {overlap:.0%}")



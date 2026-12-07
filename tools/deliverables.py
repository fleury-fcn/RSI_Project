"""Build the Studio deliverables folder for SENSOR-001.

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no diagnosis and no repair; that work is done during the recording.

  python tools/deliverables.py before   # BEFORE recording: checks the project matches the commit, writes inputs 1-6
  python tools/deliverables.py after    # AFTER recording: adds artifact 1 and final outputs 1-6, builds Deliverables.zip

Option: --dest FOLDER (default: Deliverables/ in the folder that contains the project, e.g.
.../Mercor/Deliverables, so nothing appears on the desktop or in the project tree).
The zip is written next to that folder.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
STUDY = ROOT / "outputs" / "sensor_study"
FRAMEWORK = ROOT / "src" / "model_evaluation.py"
SCRIPT = ROOT / "run_sensor_study.py"
INPUTS = {
    "input 1.csv": ROOT / "data" / "sensor_measurements.csv",
    "input 2.py": FRAMEWORK,
    "input 3.json": ROOT / "configs" / "sensor_study.json",
    "input 5.py": ROOT / "tools" / "generate_sensor_dataset.py",
    "input 6.py": SCRIPT,  # the study script as prepared before the recording
}
OUTPUTS = {
    "final output 1.py": FRAMEWORK,
    "final output 2.csv": STUDY / "comparison.csv",
    "final output 3.json": STUDY / "selected_config.json",
    "final output 4.joblib": STUDY / "models" / "model.joblib",
    "final output 5.png": STUDY / "figures" / "bias_and_test.png",
    "final output 6.pdf": STUDY / "reports" / "report.pdf",
    "artifact 1.py": SCRIPT,  # the study script as completed during the recording
}
ALL_NAMES = sorted([*INPUTS, "input 4.csv", *OUTPUTS])


def changed(*paths: str) -> list[str]:
    """Tracked files under `paths` that differ from the last commit (empty list if all are clean)."""
    out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return [line[3:] for line in out.splitlines() if not line.startswith("??")]


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def show(dest: Path, names: list[str]) -> None:
    for name in names:
        path = dest / name
        print(f"  {name:<22} {path.stat().st_size:>9,} bytes  sha256 {sha12(path)}")


def before(dest: Path) -> None:
    if STUDY.exists():
        shutil.rmtree(STUDY)
        print(f"Removed {STUDY.relative_to(ROOT)} (generated files) so every result is produced on camera.")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    if status:
        sys.exit("The project must match the last commit before recording. Fix these first:\n  "
                 + "\n  ".join(status)
                 + "\n'??' = not in the repository: move it out of the project folder."
                 + "\n' M' = modified: restore it with  git checkout -- <file>")

    from src import device_data as dd, model_evaluation as me, model_training as mt
    from src.data_processing import Task

    cfg = dd.load_study_config()
    exp = cfg["experiment"]
    dev = dd.load_development(cfg)  # checks the dataset checksum, schema and the 300/100 partition
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in INPUTS.items():
        shutil.copyfile(source, dest / name)

    print("Computing input 4: row-level CV of the 60 pool configurations, unmodified framework...")
    pool = mt.build_candidate_pool(exp["candidate_pool_size"], exp["candidate_pool_seed"])
    task = Task("row", "development", dev.X, dev.y, "data/sensor_measurements.csv (development devices)")
    with tempfile.TemporaryDirectory() as cache:  # no cache left in outputs/
        bench = me.evaluate_pool(task, pool, exp["cv_folds"], exp["cv_seed"], Path(cache))
    bench.to_csv(dest / "input 4.csv", index=False)
    print(f"Inputs written to {dest}:")
    show(dest, sorted([*INPUTS, "input 4.csv"]))


def after(dest: Path) -> None:
    for path in ("src/model_evaluation.py", "run_sensor_study.py"):
        if not changed(path):
            sys.exit(f"{path} is unchanged: the work done during the recording is missing.")
    missing = [n for n in [*INPUTS, "input 4.csv"] if not (dest / n).is_file()]
    missing += [n for n, p in OUTPUTS.items() if not p.is_file()]
    if missing:
        sys.exit("Missing (run 'before' first, then the study):\n  " + "\n  ".join(missing))
    for name, source in OUTPUTS.items():
        shutil.copyfile(source, dest / name)
    archive = dest.parent / "Deliverables.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ALL_NAMES:
            zf.write(dest / name, arcname=name)  # every file at the root of the zip
    with zipfile.ZipFile(archive) as zf:
        assert sorted(zf.namelist()) == ALL_NAMES and zf.testzip() is None
    print(f"{archive} - {len(ALL_NAMES)} files at the root, archive verified:")
    show(dest, ALL_NAMES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-001.")
    parser.add_argument("step", choices=["before", "after"])
    parser.add_argument("--dest", type=Path, default=ROOT.parent / "Deliverables")
    args = parser.parse_args()
    (before if args.step == "before" else after)(args.dest.expanduser().resolve())


if __name__ == "__main__":
    main()

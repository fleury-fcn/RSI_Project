"""Build the Studio deliverables folder for SENSOR-002 (the threshold study that continues SENSOR-001).

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no diagnosis and no repair; that work is done during the recording.

  python tools/deliverables_sensor002.py before   # BEFORE recording: inputs 1-8, SENSOR-001 results for the study
  python tools/deliverables_sensor002.py after    # AFTER recording: artifact 1 and final outputs 1-6, zip

The SENSOR-001 deliverables are read from Deliverables/ next to the project (.../Mercor/Deliverables).
The SENSOR-002 folder is Deliverables_SENSOR-002/ next to it, and the zip is written next to that folder.
Option: --dest FOLDER to change the SENSOR-002 folder.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PREVIOUS = ROOT.parent / "Deliverables"            # SENSOR-001 deliverables (its final outputs are our inputs)
RESULTS = ROOT / "results" / "sensor_001"           # where the study script reads the SENSOR-001 results
STUDY = ROOT / "outputs" / "threshold_study"
FRAMEWORK = ROOT / "src" / "model_evaluation.py"
SCRIPT = ROOT / "run_threshold_study.py"
CHAIN = {  # SENSOR-001 final outputs -> SENSOR-002 inputs
    "input 1.py": "final output 1.py",       # corrected framework module after SENSOR-001
    "input 2.csv": "final output 2.csv",     # comparison of the 60 configurations (row and device CV)
    "input 3.json": "final output 3.json",   # configuration selected in SENSOR-001
    "input 4.joblib": "final output 4.joblib",
    "input 5.png": "final output 5.png",
    "input 6.pdf": "final output 6.pdf",
}
EXTRA_INPUTS = {
    "input 7.csv": ROOT / "data" / "sensor_fresh_devices.csv",  # 200 new devices, never read before
    "input 8.py": SCRIPT,                                       # the study script as prepared before the recording
}
OUTPUTS = {
    "final output 1.py": FRAMEWORK,
    "final output 2.csv": STUDY / "threshold_by_family.csv",
    "final output 3.json": STUDY / "threshold_decision.json",
    "final output 4.joblib": STUDY / "models" / "model.joblib",
    "final output 5.png": STUDY / "figures" / "threshold_promises.png",
    "final output 6.pdf": STUDY / "reports" / "report.pdf",
    "artifact 1.py": SCRIPT,  # the study script as completed during the recording
}
ALL_NAMES = sorted([*CHAIN, *EXTRA_INPUTS, *OUTPUTS])


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def show(dest: Path, names: list[str]) -> None:
    for name in names:
        path = dest / name
        print(f"  {name:<22} {path.stat().st_size:>9,} bytes  sha256 {sha12(path)}")


def before(dest: Path) -> None:
    status = git("status", "--porcelain").splitlines()
    if status:
        sys.exit("The project must match the last commit before recording. Fix these first:\n  "
                 + "\n  ".join(status)
                 + "\nIf these are your SENSOR-001 changes, commit them first (see README, SENSOR-002).")
    if not re.search(r"groups\s*:\s*pd\.Series\s*\|\s*None", (ROOT / "src" / "data_processing.py").read_text()):
        sys.exit("The SENSOR-001 repair is not in the last commit (Task has no groups field). Commit it first.")
    missing = [p for p in CHAIN.values() if not (PREVIOUS / p).is_file()]
    if missing:
        sys.exit(f"SENSOR-001 deliverables missing in {PREVIOUS}:\n  " + "\n  ".join(missing))
    if STUDY.exists():
        shutil.rmtree(STUDY)
        print(f"Removed {STUDY.relative_to(ROOT)} (generated files) so every result is produced on camera.")

    from src import device_data as dd
    cfg = dd.load_study_config()
    dd.load_development(cfg)  # checks the dataset checksum and the device partition
    fresh = cfg["fresh_devices"]
    if hashlib.sha256(EXTRA_INPUTS["input 7.csv"].read_bytes()).hexdigest() != fresh["sha256"]:
        sys.exit("data/sensor_fresh_devices.csv does not match the checksum in configs/sensor_study.json.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PREVIOUS / "final output 2.csv", RESULTS / "comparison.csv")
    shutil.copyfile(PREVIOUS / "final output 3.json", RESULTS / "selected_config.json")
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in CHAIN.items():
        shutil.copyfile(PREVIOUS / source, dest / name)
    for name, source in EXTRA_INPUTS.items():
        shutil.copyfile(source, dest / name)
    print(f"SENSOR-001 results copied to {RESULTS.relative_to(ROOT)} for the study script.")
    print(f"Inputs written to {dest}:")
    show(dest, sorted([*CHAIN, *EXTRA_INPUTS]))


def after(dest: Path) -> None:
    changed = {line[3:] for line in git("status", "--porcelain").splitlines() if not line.startswith("??")}
    for path in ("src/model_evaluation.py", "run_threshold_study.py"):
        if path not in changed:
            sys.exit(f"{path} is unchanged: the work done during the recording is missing.")
    missing = [n for n in [*CHAIN, *EXTRA_INPUTS] if not (dest / n).is_file()]
    missing += [n for n, p in OUTPUTS.items() if not p.is_file()]
    if missing:
        sys.exit("Missing (run 'before' first, then the study):\n  " + "\n  ".join(missing))
    for name, source in OUTPUTS.items():
        shutil.copyfile(source, dest / name)
    archive = dest.parent / f"{dest.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ALL_NAMES:
            zf.write(dest / name, arcname=name)  # every file at the root of the zip
    with zipfile.ZipFile(archive) as zf:
        assert sorted(zf.namelist()) == ALL_NAMES and zf.testzip() is None
    print(f"{archive} - {len(ALL_NAMES)} files at the root, archive verified:")
    show(dest, ALL_NAMES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-002.")
    parser.add_argument("step", choices=["before", "after"])
    parser.add_argument("--dest", type=Path, default=ROOT.parent / "Deliverables_SENSOR-002")
    args = parser.parse_args()
    (before if args.step == "before" else after)(args.dest.expanduser().resolve())


if __name__ == "__main__":
    main()

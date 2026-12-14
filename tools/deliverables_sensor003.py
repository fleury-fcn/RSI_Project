"""Build the Studio deliverables folder for SENSOR-003 (the promotion study that continues SENSOR-001).

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no measurement and no repair; that work is done during the recording.

  python tools/deliverables_sensor003.py before   # BEFORE recording: checks, inputs 1-9, clean outputs
  python tools/deliverables_sensor003.py after    # AFTER recording: artifact 1 and final outputs 1-6, zip

Inputs 1-6 are the SENSOR-001 final outputs. They are read from the SENSOR-002 deliverables folder, where they
already are as "input 1" to "input 6" (default: Deliverables_SENSOR-002 in the folder that contains the Projects
folder, e.g. ~/Documents). A folder with the SENSOR-001 names ("final output 1" ...) also works: --previous FOLDER.
The SENSOR-003 folder is Deliverables_SENSOR-003 next to it (--dest FOLDER to change it); the zip goes next to it.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results" / "sensor_001"          # where the study script reads the SENSOR-001 results
STUDY = ROOT / "outputs" / "promotion_study"
CACHE = ROOT / "outputs" / "cache" / "promotion_study"
MODULE = ROOT / "src" / "optimization.py"
SCRIPT = ROOT / "run_promotion_study.py"
BATCH = ROOT / "data" / "sensor_fresh_devices_2.csv"
CHAIN = ["input 1.py", "input 2.csv", "input 3.json", "input 4.joblib", "input 5.png", "input 6.pdf"]
EXTRA_INPUTS = {
    "input 7.py": MODULE,    # the framework's adaptive search module, before the recording
    "input 8.csv": BATCH,    # second batch of 200 new devices, never read before
    "input 9.py": SCRIPT,    # the study script as prepared before the recording
}
OUTPUTS = {
    "final output 1.py": MODULE,
    "final output 2.csv": STUDY / "promotion_history.csv",
    "final output 3.json": STUDY / "promotion_decision.json",
    "final output 4.joblib": STUDY / "models" / "model.joblib",
    "final output 5.png": STUDY / "figures" / "promotion.png",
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


def chain_source(previous: Path, name: str) -> Path:
    """SENSOR-001 final output N, found as "input N" (SENSOR-002 folder) or "final output N" (SENSOR-001 folder)."""
    for candidate in (previous / name, previous / name.replace("input", "final output")):
        if candidate.is_file():
            return candidate
    sys.exit(f"Missing in {previous}: {name} (or {name.replace('input', 'final output')}).")


def before(previous: Path, dest: Path) -> None:
    status = git("status", "--porcelain").splitlines()
    if status:
        sys.exit("The project must match the last commit before recording. Fix these first:\n  "
                 + "\n  ".join(status)
                 + "\nIf these are your SENSOR-002 changes, commit them first (see README, SENSOR-003).")
    if "def promote" in MODULE.read_text():
        sys.exit("src/optimization.py already has promote(): it is written during the recording.")
    sources = {name: chain_source(previous, name) for name in CHAIN}

    from src import device_data as dd
    cfg = dd.load_study_config()
    dd.load_development(cfg)  # checks the dataset checksum and the device partition
    if hashlib.sha256(BATCH.read_bytes()).hexdigest() != cfg["fresh_devices_2"]["sha256"]:
        sys.exit("data/sensor_fresh_devices_2.csv does not match the checksum in configs/sensor_study.json.")
    if json.loads(sources["input 3.json"].read_text()).get("selected") is None:
        sys.exit(f"{sources['input 3.json']} is not the SENSOR-001 selected configuration.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, target in (("input 2.csv", "comparison.csv"), ("input 3.json", "selected_config.json")):
        if (RESULTS / target).is_file() and not filecmp.cmp(sources[name], RESULTS / target, shallow=False):
            sys.exit(f"results/sensor_001/{target} differs from {sources[name]}. Check which one is SENSOR-001.")
        shutil.copyfile(sources[name], RESULTS / target)
    for folder in (STUDY, CACHE):
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Removed {folder.relative_to(ROOT)} (generated files) so every result is produced on camera.")

    dest.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        shutil.copyfile(source, dest / name)
    for name, source in EXTRA_INPUTS.items():
        shutil.copyfile(source, dest / name)
    print(f"SENSOR-001 results in {RESULTS.relative_to(ROOT)} checked for the study script.")
    print(f"Inputs written to {dest}:")
    show(dest, sorted([*CHAIN, *EXTRA_INPUTS]))


def after(dest: Path) -> None:
    changed = {line[3:] for line in git("status", "--porcelain").splitlines() if not line.startswith("??")}
    for path in ("src/optimization.py", "run_promotion_study.py"):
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
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-003.")
    parser.add_argument("step", choices=["before", "after"])
    parser.add_argument("--previous", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-002")
    parser.add_argument("--dest", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-003")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    before(args.previous.expanduser().resolve(), dest) if args.step == "before" else after(dest)


if __name__ == "__main__":
    main()

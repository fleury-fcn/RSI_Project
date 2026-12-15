"""Build the Studio deliverables folder for SENSOR-004 (the calibration study that continues SENSOR-002).

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no measurement and no repair; that work is done during the recording.

  python tools/deliverables_sensor004.py before   # BEFORE recording: checks, inputs 1-9, clean outputs
  python tools/deliverables_sensor004.py after    # AFTER recording: artifact 1 and final outputs 1-6, zip

Re-recording: input 8 is the fourth batch of new devices (the third was read once in the first recording), and
input 9 keeps only the set-up and generic tools; the study is written during the recording.

Inputs 1-6 are the SENSOR-002 final outputs, read from the SENSOR-002 deliverables folder as "final output 1" to
"final output 6" (default: Deliverables_SENSOR-002 in the folder that contains the Projects folder, e.g.
~/Documents; --previous FOLDER to change it). The SENSOR-004 folder is Deliverables_SENSOR-004 next to it
(--dest FOLDER to change it); the zip goes next to it.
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
RESULTS = ROOT / "results" / "sensor_002"          # where the study script reads the SENSOR-002 results
STUDY = ROOT / "outputs" / "calibration_study"
MODULE = ROOT / "src" / "error_analysis.py"
SCRIPT = ROOT / "run_calibration_study.py"
BATCH = ROOT / "data" / "sensor_fresh_devices_4.csv"  # re-recording: the third batch was read once
CHAIN = ["input 1.py", "input 2.csv", "input 3.json", "input 4.joblib", "input 5.png", "input 6.pdf"]
EXTRA_INPUTS = {
    "input 7.py": MODULE,    # the framework's threshold and decision module, before the recording
    "input 8.csv": BATCH,    # fourth batch of 200 new devices, never read before
    "input 9.py": SCRIPT,    # the study script as prepared: set-up and generic tools only
}
OUTPUTS = {
    "final output 1.py": MODULE,
    "final output 2.csv": STUDY / "calibration_comparison.csv",
    "final output 3.json": STUDY / "calibration_decision.json",
    "final output 4.joblib": STUDY / "models" / "model.joblib",
    "final output 5.png": STUDY / "figures" / "calibration.png",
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
    """SENSOR-002 final output N (our input N)."""
    candidate = previous / name.replace("input", "final output")
    if candidate.is_file():
        return candidate
    sys.exit(f"Missing in {previous}: {candidate.name}.")


def before(previous: Path, dest: Path) -> None:
    status = git("status", "--porcelain").splitlines()
    if status:
        sys.exit("The project must match the last commit before recording. Fix these first:\n  "
                 + "\n  ".join(status)
                 + "\nIf these are changes from an earlier recording, commit them first (see README, SENSOR-004).")
    if "def calibration_map" in MODULE.read_text():
        sys.exit("src/error_analysis.py already has calibration_map(): it is written during the recording.")
    if "def oof(" in SCRIPT.read_text():
        sys.exit("run_calibration_study.py already has oof(): the study is written during the recording.")
    sources = {name: chain_source(previous, name) for name in CHAIN}

    from src import device_data as dd
    cfg = dd.load_study_config()
    dd.load_development(cfg)  # checks the dataset checksum and the device partition
    section = cfg["calibration"]["new_devices_section"]
    if section != "fresh_devices_4" or (ROOT / "data" / Path(cfg[section]["path"]).name) != BATCH:
        sys.exit(f"configs/sensor_study.json: calibration.new_devices_section is {section}, expected fresh_devices_4.")
    if hashlib.sha256(BATCH.read_bytes()).hexdigest() != cfg[section]["sha256"]:
        sys.exit(f"{BATCH.relative_to(ROOT)} does not match the checksum in configs/sensor_study.json.")
    if json.loads(sources["input 3.json"].read_text()).get("threshold") is None:
        sys.exit(f"{sources['input 3.json']} is not the SENSOR-002 threshold decision.")
    import joblib
    deployed = joblib.load(sources["input 4.joblib"])
    if not {"pipeline", "config", "threshold"} <= set(deployed):
        sys.exit(f"{sources['input 4.joblib']} is not the SENSOR-002 final pipeline (pipeline, config, threshold).")

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, target in (("input 3.json", "threshold_decision.json"), ("input 4.joblib", "model.joblib")):
        if (RESULTS / target).is_file() and not filecmp.cmp(sources[name], RESULTS / target, shallow=False):
            sys.exit(f"results/sensor_002/{target} differs from {sources[name]}. Check which one is SENSOR-002.")
        shutil.copyfile(sources[name], RESULTS / target)
    for folder in (STUDY,):
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Removed {folder.relative_to(ROOT)} (generated files) so every result is produced on camera.")

    dest.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        shutil.copyfile(source, dest / name)
    for name, source in EXTRA_INPUTS.items():
        shutil.copyfile(source, dest / name)
    print(f"SENSOR-002 results in {RESULTS.relative_to(ROOT)} checked for the study script.")
    print(f"Inputs written to {dest}:")
    show(dest, sorted([*CHAIN, *EXTRA_INPUTS]))


def after(dest: Path) -> None:
    changed = {line[3:] for line in git("status", "--porcelain").splitlines() if not line.startswith("??")}
    for path in ("src/error_analysis.py", "run_calibration_study.py"):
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
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-004.")
    parser.add_argument("step", choices=["before", "after"])
    parser.add_argument("--previous", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-002")
    parser.add_argument("--dest", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-004")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    before(args.previous.expanduser().resolve(), dest) if args.step == "before" else after(dest)


if __name__ == "__main__":
    main()

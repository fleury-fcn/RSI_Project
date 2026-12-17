"""Build the Studio deliverables folder for SENSOR-005 (the drift study that continues SENSOR-002).

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no measurement and no decision; that work is done during the recording.

  python tools/deliverables_sensor005.py before   # BEFORE recording: checks, inputs 1-9, clean outputs
  python tools/deliverables_sensor005.py after    # AFTER recording: artifact 1 and final outputs 1-5, zip

Inputs 1-6 are the SENSOR-002 final outputs, read from the SENSOR-002 deliverables folder as "final output 1" to
"final output 6" (default: Deliverables_SENSOR-002 in the folder that contains the Projects folder, e.g.
~/Documents; --previous FOLDER to change it). Input 1 is the evaluation module the recording starts from, so
src/model_evaluation.py must be identical to it. The SENSOR-005 folder is Deliverables_SENSOR-005 next to it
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
STUDY = ROOT / "outputs" / "drift_study"
MODULE = ROOT / "src" / "model_evaluation.py"
SCRIPT = ROOT / "run_drift_study.py"
DATASET = ROOT / "data" / "sensor_measurements.csv"
SITE = ROOT / "data" / "sensor_site_2.csv"
CHAIN = ["input 1.py", "input 2.csv", "input 3.json", "input 4.joblib", "input 5.png", "input 6.pdf"]
EXTRA_INPUTS = {
    "input 7.csv": DATASET,  # the sensor dataset of the framework (the 300 development devices are used)
    "input 8.csv": SITE,     # 200 devices of the second site, never read before the recording
    "input 9.py": SCRIPT,    # the study script as prepared: set-up and generic tools only
}
OUTPUTS = {
    "final output 1.py": MODULE,
    "final output 2.csv": STUDY / "drift_table.csv",
    "final output 3.json": STUDY / "drift_decision.json",
    "final output 4.png": STUDY / "figures" / "drift.png",
    "final output 5.pdf": STUDY / "reports" / "report.pdf",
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
                 + "\nIf these are changes from an earlier recording, commit them first (see README, SENSOR-005).")
    for name, text in (("src/model_evaluation.py", "def drift_check"), ("src/model_evaluation.py", "def reliance"),
                       ("run_drift_study.py", "pairs = ")):
        if text in (ROOT / name).read_text():
            sys.exit(f"{name} already contains '{text}': it is written during the recording.")
    sources = {name: chain_source(previous, name) for name in CHAIN}
    if not filecmp.cmp(sources["input 1.py"], MODULE, shallow=False):
        sys.exit(f"src/model_evaluation.py differs from {sources['input 1.py']} (SENSOR-002 final output 1). "
                 "The recording must start from that module.")

    from src import device_data as dd
    cfg = dd.load_study_config()
    dd.load_development(cfg)  # checks the dataset checksum and the device partition
    section = cfg["drift"]["new_site_section"]
    if section != "site_2" or (ROOT / "data" / Path(cfg[section]["path"]).name) != SITE:
        sys.exit(f"configs/sensor_study.json: drift.new_site_section is {section}, expected site_2.")
    if hashlib.sha256(SITE.read_bytes()).hexdigest() != cfg[section]["sha256"]:
        sys.exit(f"{SITE.relative_to(ROOT)} does not match the checksum in configs/sensor_study.json.")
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
    if STUDY.exists():
        shutil.rmtree(STUDY)
        print(f"Removed {STUDY.relative_to(ROOT)} (generated files) so every result is produced on camera.")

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
    for path in ("src/model_evaluation.py", "run_drift_study.py"):
        if path not in changed:
            sys.exit(f"{path} is unchanged: the work done during the recording is missing.")
    if not json.loads((STUDY / "drift_decision.json").read_text()).get("labels_read"):
        sys.exit("The label check has not run: run the study to the end (write_report) first.")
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
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-005.")
    parser.add_argument("step", choices=["before", "after"])
    parser.add_argument("--previous", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-002")
    parser.add_argument("--dest", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-005")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    before(args.previous.expanduser().resolve(), dest) if args.step == "before" else after(dest)


if __name__ == "__main__":
    main()

"""Build the Studio deliverables folder for SENSOR-003 (the promotion study that continues SENSOR-001).

Packaging only: this script copies files under their exact Studio names and checks that nothing is
missing. It performs no measurement and no repair; that work is done during the recording.

  python tools/deliverables_sensor003.py before   # BEFORE recording: checks, inputs 1-9, clean outputs
  python tools/deliverables_sensor003.py after    # AFTER recording: final outputs 1-6, zip
  python tools/deliverables_sensor003.py verify   # runs final output 1 from a fresh extraction of the zip

Re-recording (v12, after the audit of Dec 18): the study script is prepared with the set-up and generic tools only
(data, configurations, device folds with the guard, fold scores, the call of the framework's search, the loop's
current rule, the fit of one configuration, table helpers, freeze, fresh_test, write_report). The study is typed on
camera (30 short lines): the nested estimate, the comparison of the rules with the paired gain and the optimism,
promote() in src/optimization.py, the decision rule, and the calls that freeze, confirm once and report. The single
confirmation reads the batch named by promotion.new_devices_section in configs/sensor_study.json (the fifth batch,
fresh_devices_5: the second batch was read during the earlier recordings).

Final output 1 is the runnable project (review of Dec 18): run_promotion_study.py as completed, src/ with the
promote() rule, the study configuration, the development data and the 200 new devices at the paths the driver
expects, the SENSOR-001 results it reads, and requirements.txt. Run it from inside that folder:
  pip install -r requirements.txt && python run_promotion_study.py

Inputs 1-6 are the SENSOR-001 final outputs. They are looked for in --previous (default: Deliverables_SENSOR-002 in
the folder that contains the Projects folder, e.g. ~/Documents), then in the deliverables folders and zips of
SENSOR-002, SENSOR-001 and earlier SENSOR-003 takes, then in Deliverables*.zip in Downloads. A source is used only
if it holds all six ("input N" or "final output N") and its inputs 2 and 3 are the SENSOR-001 results.
The SENSOR-003 folder is Deliverables_SENSOR-003 next to it (--dest FOLDER to change it); the zip goes next to it.
'before' moves the folder of an earlier take aside (Deliverables_SENSOR-003_take4, ...), so no file of an earlier
take is mixed with this one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results" / "sensor_001"          # where the study script reads the SENSOR-001 results
STUDY = ROOT / "outputs" / "promotion_study"
CACHE = ROOT / "outputs" / "cache" / "promotion_study"
MODULE = ROOT / "src" / "optimization.py"
SCRIPT = ROOT / "run_promotion_study.py"
STUDY_MARKERS = ("def nested", "def compare", "check(fold_scores", "table.query", "decision = freeze")
CHAIN = ["input 1.py", "input 2.csv", "input 3.json", "input 4.joblib", "input 5.png", "input 6.pdf"]
PROJECT = "final output 1"  # folder: the runnable project (see project_files)
OUTPUTS = {
    "final output 2.csv": STUDY / "promotion_history.csv",
    "final output 3.json": STUDY / "promotion_decision.json",
    "final output 4.joblib": STUDY / "models" / "model.joblib",
    "final output 5.png": STUDY / "figures" / "promotion.png",
    "final output 6.pdf": STUDY / "reports" / "report.pdf",
}
STALE = ["final output 1.py", "artifact 1.py"]  # names of the first submission, replaced by the project folder


def study_config() -> dict:
    from src import device_data as dd
    return dd.load_study_config()


def batch_section(cfg: dict) -> str:
    return cfg["promotion"]["new_devices_section"]


def batch_path(cfg: dict) -> Path:
    return (Path(cfg["_path"]).parent / cfg[batch_section(cfg)]["path"]).resolve()


def extra_inputs(cfg: dict) -> dict[str, Path]:
    return {
        "input 7.py": MODULE,            # the framework's adaptive search module, before the recording
        "input 8.csv": batch_path(cfg),  # the batch of 200 new devices, never read before the recording
        "input 9.py": SCRIPT,            # the study script as prepared before the recording
    }


def project_readme(cfg: dict) -> str:
    return f"""SENSOR-003 promotion study - runnable project (final output 1)

Run from this folder, with the Python version requirements.txt was written for:
  python -m pip install -r requirements.txt
  python run_promotion_study.py

run_promotion_study.py   the study script as completed during the recording
src/optimization.py      the adaptive search module with promote(), the paired promotion rule
configs/                 study configuration (sensor_study.json) and the device partition it checks
data/                    development data (sensor_measurements.csv) and the 200 new devices ({batch_path(cfg).name})
results/sensor_001/      SENSOR-001 comparison and selected configuration (inputs 2 and 3), read by the script

The run writes its results to outputs/promotion_study/ (history, decision, model, chart, report).
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def sha12(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def show(dest: Path, names: list[str]) -> None:
    for name in names:
        path = dest / name
        print(f"  {name:<22} {path.stat().st_size:>9,} bytes  sha256 {sha12(path.read_bytes())}")


def chain_candidates(previous: Path) -> list[Path]:
    """Where inputs 1-6 (the SENSOR-001 final outputs) can be: --previous, then the deliverables folders and zips of
    SENSOR-002, SENSOR-001 and earlier SENSOR-003 takes under Documents, then Deliverables zips in Downloads."""
    docs, downloads = ROOT.parent.parent, Path.home() / "Downloads"
    hits: list[Path] = [previous]
    for task in ("SENSOR-002", "SENSOR-001", "SENSOR-003"):
        for depth in ("", "*/", "*/*/"):
            hits += sorted(docs.glob(f"{depth}Deliverables_{task}*"))
            hits += sorted(downloads.glob(f"{depth}Deliverables_{task}*"))
    hits += sorted(downloads.glob("Deliverables*.zip"), key=lambda z: z.stat().st_mtime, reverse=True)
    seen, out = set(), []
    for h in hits:
        if h.resolve() not in seen and (h.is_dir() or (h.is_file() and h.suffix == ".zip")):
            seen.add(h.resolve())
            out.append(h)
    return out


def read_chain(source: Path) -> dict[str, bytes] | str:
    """Inputs 1-6 from one folder or zip ("input N" or "final output N"), or the reason they cannot be used."""
    files: dict[str, bytes] = {}
    if source.is_dir():
        for name in CHAIN:
            for cand in (source / name, source / name.replace("input", "final output")):
                if cand.is_file():
                    files[name] = cand.read_bytes()
                    break
    else:
        try:
            with zipfile.ZipFile(source) as zf:
                by_base = {}
                for member in zf.namelist():
                    by_base.setdefault(member.rsplit("/", 1)[-1], member)
                for name in CHAIN:
                    for cand in (name, name.replace("input", "final output")):
                        if cand in by_base:
                            files[name] = zf.read(by_base[cand])
                            break
        except (OSError, zipfile.BadZipFile):
            return "not a readable zip"
    missing = [n for n in CHAIN if n not in files]
    if missing:
        return "no " + ", ".join(missing)
    try:
        config = json.loads(files["input 3.json"])
    except ValueError:
        return "input 3.json is not JSON"
    if "selected" not in config or "candidate_pool_size" not in config:
        return "input 3.json is not the SENSOR-001 selected configuration"
    if not files["input 2.csv"].startswith(b"task,pool_index,config_id"):
        return "input 2.csv is not the SENSOR-001 comparison"
    for name, target in (("input 2.csv", "comparison.csv"), ("input 3.json", "selected_config.json")):
        if (RESULTS / target).is_file() and (RESULTS / target).read_bytes() != files[name]:
            return f"{name} differs from results/sensor_001/{target}"
    return files


def find_chain(previous: Path) -> tuple[dict[str, bytes], Path]:
    """Inputs 1-6 from the first folder or zip that holds all six and matches SENSOR-001."""
    rejected = []
    for source in chain_candidates(previous):
        found = read_chain(source)
        if isinstance(found, dict):
            return found, source
        rejected.append(f"{source}: {found}")
    sys.exit("Inputs 1-6 (the SENSOR-001 final outputs) were not found.\n  "
             + ("\n  ".join(rejected) if rejected else f"{previous}: folder missing")
             + "\nFix: in Studio, open the SENSOR-002 task (or SENSOR-003), download Deliverables.zip into "
               "Downloads, then run 'before' again. Or give the folder: --previous FOLDER.")


def set_aside(dest: Path) -> None:
    """Move the folder (and zip) of an earlier take aside, so that no earlier file is mixed with this take."""
    if not dest.exists() or not any(dest.iterdir()):
        return
    n = 4
    while (dest.parent / f"{dest.name}_take{n}").exists():
        n += 1
    target = dest.parent / f"{dest.name}_take{n}"
    dest.rename(target)
    archive = dest.parent / f"{dest.name}.zip"
    if archive.is_file():
        archive.rename(dest.parent / f"{dest.name}_take{n}.zip")
    print(f"Earlier take moved aside: {target.name} (nothing deleted).")


def before(previous: Path, dest: Path) -> None:
    status = git("status", "--porcelain").splitlines()
    if status:
        sys.exit("The project must match the last commit before recording. Fix these first:\n  "
                 + "\n  ".join(status)
                 + "\nIf these are your SENSOR-005 changes, commit them first (see the script, step 0.1).")
    if "def promote" in MODULE.read_text():
        sys.exit("src/optimization.py already has promote(): it is written during the recording. "
                 "Restore it with: git checkout origin/main -- src/optimization.py")
    typed = [m for m in STUDY_MARKERS if m in SCRIPT.read_text()]
    if typed:
        sys.exit(f"run_promotion_study.py already contains {', '.join(typed)}: the study is written during the "
                 "recording. Restore it with: git checkout origin/main -- run_promotion_study.py")
    cfg = study_config()
    section = batch_section(cfg)
    stored = STUDY / "fresh_result.json"
    if stored.is_file() and json.loads(stored.read_text()).get("section") == section:
        sys.exit(f"The new devices of {section} were already read (outputs/promotion_study/fresh_result.json): "
                 "they can no longer be the single confirmation. Tell me before recording.")
    chain, chain_from = find_chain(previous)

    from src import device_data as dd
    dd.load_development(cfg)  # checks the dataset checksum and the device partition
    batch = batch_path(cfg)
    if not batch.is_file() or hashlib.sha256(batch.read_bytes()).hexdigest() != cfg[section]["sha256"]:
        sys.exit(f"{batch.name} is missing or does not match the checksum in configs/sensor_study.json.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, target in (("input 2.csv", "comparison.csv"), ("input 3.json", "selected_config.json")):
        (RESULTS / target).write_bytes(chain[name])
    for folder in (STUDY, CACHE):
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Removed {folder.relative_to(ROOT)} (generated files) so every result is produced on camera.")

    set_aside(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in chain.items():
        (dest / name).write_bytes(content)
    for name, source in extra_inputs(cfg).items():
        shutil.copyfile(source, dest / name)
    print(f"Inputs 1-6 (SENSOR-001 final outputs) taken from {chain_from}.")
    print(f"SENSOR-001 results in {RESULTS.relative_to(ROOT)} checked for the study script.")
    print(f"New devices for the single confirmation: {section} ({batch.name}), checksum OK, never read.")
    print(f"Inputs written to {dest}:")
    show(dest, sorted([*CHAIN, *extra_inputs(cfg)]))


def input_source(name: str, previous: Path, cfg: dict) -> tuple[bytes, str]:
    """Input file as it was before the recording, and where it was found (when 'before' did not write it)."""
    if name == "input 2.csv" and (RESULTS / "comparison.csv").is_file():
        return (RESULTS / "comparison.csv").read_bytes(), "results/sensor_001/comparison.csv"
    if name == "input 3.json" and (RESULTS / "selected_config.json").is_file():
        return (RESULTS / "selected_config.json").read_bytes(), "results/sensor_001/selected_config.json"
    if name in CHAIN:
        chain, chain_from = find_chain(previous)
        return chain[name], str(chain_from)
    if name == "input 8.csv":
        return batch_path(cfg).read_bytes(), batch_path(cfg).relative_to(ROOT).as_posix()
    rel = extra_inputs(cfg)[name].relative_to(ROOT).as_posix()  # inputs 7 and 9: as committed before recording
    content = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout
    return content, f"HEAD:{rel}"


def project_files(cfg: dict) -> dict[str, bytes]:
    """The runnable project: relative path -> content. src/optimization.py and the study script as they are now
    (typed during the recording); the other src modules as committed (HEAD), so unrelated work in progress in
    another task is left out; configuration, data and SENSOR-001 results the script reads."""
    files: dict[str, bytes] = {"README.txt": project_readme(cfg).encode()}
    for rel in git("ls-files", "src").split():
        if not rel.endswith(".py"):
            continue
        if rel == "src/optimization.py":
            files[rel] = MODULE.read_bytes()
        else:
            files[rel] = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True,
                                        check=True).stdout
    for rel in ("run_promotion_study.py", "requirements.txt", "configs/sensor_study.json",
                "configs/device_partition.json", "configs/rsi_framework.json", "data/sensor_measurements.csv",
                batch_path(cfg).relative_to(ROOT).as_posix(), "results/sensor_001/comparison.csv",
                "results/sensor_001/selected_config.json"):
        files[rel] = (ROOT / rel).read_bytes()
    return files


def after(dest: Path, previous: Path) -> None:
    cfg = study_config()
    changed = {line[3:] for line in git("status", "--porcelain").splitlines() if not line.startswith("??")}
    for path in ("src/optimization.py", "run_promotion_study.py"):
        if path not in changed:
            sys.exit(f"{path} is unchanged: the work done during the recording is missing.")
    if "def promote" not in MODULE.read_text():
        sys.exit("src/optimization.py has no promote(): the work done during the recording is missing.")
    missing = [n for n, p in OUTPUTS.items() if not p.is_file()]
    if missing:
        sys.exit("Missing (run the study first):\n  " + "\n  ".join(missing))
    decision = json.loads(OUTPUTS["final output 3.json"].read_text())
    if not decision.get("new_devices_read"):
        sys.exit("final output 3.json says the new devices were not read: run the study once more, then 'after'.")
    dest.mkdir(parents=True, exist_ok=True)
    inputs = sorted([*CHAIN, *extra_inputs(cfg)])
    for name in inputs:
        content, origin = input_source(name, previous, cfg)
        if not (dest / name).is_file():
            (dest / name).write_bytes(content)
            print(f"  {name:<15} restored from {origin}")
        elif name in ("input 8.csv", "input 9.py", "input 7.py") and (dest / name).read_bytes() != content:
            sys.exit(f"{dest / name} is not the file of this take ({origin}). Run 'before' for a new take.")
    for name in STALE:
        (dest / name).unlink(missing_ok=True)
    if (dest / PROJECT).exists():
        shutil.rmtree(dest / PROJECT)
    files = project_files(cfg)
    for rel, content in files.items():
        (dest / PROJECT / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / PROJECT / rel).write_bytes(content)
    for name, source in OUTPUTS.items():
        shutil.copyfile(source, dest / name)
    top = sorted([*inputs, *OUTPUTS])
    entries = top + sorted(f"{PROJECT}/{rel}" for rel in files)
    archive_out = dest.parent / f"{dest.name}.zip"
    with zipfile.ZipFile(archive_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for entry in entries:
            zf.write(dest / entry, arcname=entry)
    with zipfile.ZipFile(archive_out) as zf:
        assert sorted(zf.namelist()) == sorted(entries) and zf.testzip() is None
    print(f"{archive_out} - archive verified: {len(top)} files at the root and the folder '{PROJECT}' "
          f"({len(files)} files):")
    show(dest, top)
    print(f"  {PROJECT}/  run_promotion_study.py, src/ ({sum(r.startswith('src/') for r in files)} modules), "
          f"configs/, data/, results/sensor_001/, requirements.txt, README.txt")
    print("Next: python tools/deliverables_sensor003.py verify   (runs final output 1 from a fresh extraction)")


def verify(dest: Path) -> None:
    """Extract the zip into an empty temporary folder, run the study from 'final output 1' exactly as a reviewer
    would, and check that it reproduces the delivered decision and the F1 on the 200 new devices."""
    import tempfile
    archive = dest.parent / f"{dest.name}.zip"
    if not archive.is_file():
        sys.exit(f"{archive} not found: run 'after' first.")
    delivered = json.loads((dest / "final output 3.json").read_text())
    local = json.loads((STUDY / "fresh_result.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        project = Path(tmp) / PROJECT
        print(f"Fresh extraction in {tmp}; running run_promotion_study.py from '{PROJECT}' (a few minutes)...")
        started = time.perf_counter()
        run = subprocess.run([sys.executable, "run_promotion_study.py"], cwd=project)
        if run.returncode != 0:
            sys.exit(f"The project did not run from the fresh extraction (exit code {run.returncode}).")
        rerun = json.loads((project / "outputs" / "promotion_study" / "promotion_decision.json").read_text())
        fresh = json.loads((project / "outputs" / "promotion_study" / "fresh_result.json").read_text())
        same = all(rerun[k] == delivered[k] for k in ("rule", "config_id", "loop_promise_f1", "nested_f1"))
        same = same and abs(fresh["f1"] - local["f1"]) < 1e-12
        print(f"Run from the fresh extraction: {time.perf_counter() - started:.0f} s. Decision {rerun['rule']}, "
              f"{rerun['config_id']}, nested F1 {rerun['nested_f1']:.4f}; 200 new devices F1 {fresh['f1']:.3f}.")
        if not same:
            sys.exit("The fresh run does not reproduce final output 3.json and the new-device F1: tell me before "
                     "uploading.")
        print("Verified: final output 1 runs from a fresh extraction and reproduces final output 3.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Studio deliverables folder for SENSOR-003.")
    parser.add_argument("step", choices=["before", "after", "verify"])
    parser.add_argument("--previous", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-002")
    parser.add_argument("--dest", type=Path, default=ROOT.parent.parent / "Deliverables_SENSOR-003")
    args = parser.parse_args()
    dest, previous = args.dest.expanduser().resolve(), args.previous.expanduser().resolve()
    if args.step == "before":
        before(previous, dest)
    elif args.step == "after":
        after(dest, previous)
    else:
        verify(dest)


if __name__ == "__main__":
    main()

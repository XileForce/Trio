"""Install, launch and drive the standalone synthetic app on a booted simulator."""
import argparse
import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

APP_ID = "org.aegis.syntheticresearch"


def sim(*args):
    return subprocess.check_output(["xcrun", "simctl", *args], text=True).strip()


def wait_for(root, name):
    deadline = time.monotonic() + 90
    target = root / name
    while time.monotonic() < deadline:
        if (root / "failed.txt").exists():
            raise RuntimeError((root / "failed.txt").read_text())
        if target.exists():
            return
        time.sleep(0.2)
    raise RuntimeError(f"App did not produce {target}")


def stop(device):
    subprocess.run(["xcrun", "simctl", "terminate", device, APP_ID],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def archive_bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in (root / "archives").glob("*/*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("app", type=Path, help="Built simulator .app with staged SyntheticFixtures")
    parser.add_argument("output", type=Path, help="New evidence directory")
    args = parser.parse_args()
    args.output.mkdir()
    sim("status_bar", args.device, "override", "--time", "9:41", "--dataNetwork", "wifi",
        "--wifiMode", "active", "--wifiBars", "3", "--cellularMode", "active",
        "--cellularBars", "4", "--batteryState", "discharging", "--batteryLevel", "100")
    stop(args.device)
    sim("install", args.device, str(args.app))
    documents = Path(sim("get_app_container", args.device, APP_ID, "data")) / "Documents"
    runs = {}
    try:
        for name, scenario, flags in (
            ("forecast", "ordinary", ["--benchmark"]),
            ("diagnostics", "ordinary", ["--diagnostics"]),
            ("missing-context", "missingContext", []),
            ("unavailable", "unavailableModel", []),
            ("invalid", "invalidArtifact", []),
            ("interrupted", "interrupted", []),
            ("storage-failure", "storageFailure", ["--diagnostics"]),
        ):
            stop(args.device)
            run_id = runs["forecast"]["run_id"] if name == "diagnostics" else str(uuid.uuid4()).upper()
            root = documents / run_id
            target = "interrupted.txt" if scenario == "interrupted" else f"result-{scenario}.json"
            previous = archive_bytes(root)
            if name == "diagnostics":
                # Keep the first report and archives; wait for the new process's report.
                (root / target).unlink()
            pid = sim("launch", args.device, APP_ID, "--fixture", scenario, "--run-id", run_id, *flags)
            wait_for(root, target)
            current = archive_bytes(root)
            if name == "diagnostics" and (
                len(previous) != 2 or len(current) != 4 or
                any(current.get(path) != content for path, content in previous.items())
            ):
                raise RuntimeError("Re-export did not preserve the original generation byte-for-byte")
            if name in {"forecast", "diagnostics", "missing-context", "storage-failure"}:
                # The persisted report precedes the SwiftUI state update.
                time.sleep(0.6)
                sim("io", args.device, "screenshot", str(args.output / f"{name}.png"))
            shutil.copytree(root, args.output / name, ignore=shutil.ignore_patterns("benchmark", "blocked"))
            runs[name] = {"run_id": run_id, "process": pid}
            print(f"{name}: {pid}; {target}; {len(current) // 2} published archive(s)", flush=True)
        (args.output / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    finally:
        sim("status_bar", args.device, "clear")


if __name__ == "__main__":
    main()

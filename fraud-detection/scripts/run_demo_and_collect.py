from __future__ import annotations

import subprocess
import time
import sys
from pathlib import Path
from datetime import datetime
import shutil


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "reports"
COMPOSE_FILE = ROOT / "docker" / "docker-compose.yml"


def run_cmd(cmd, cwd=ROOT, check=True):
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    if check and res.returncode != 0:
        raise SystemExit(res.returncode)
    return res


def wait_for_container(name: str, timeout: int = 120) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = subprocess.run(["docker", "ps", "--filter", f"name={name}", "--format", "{{.Names}}"], capture_output=True, text=True)
        if name in r.stdout:
            return True
        time.sleep(2)
    return False


def main(start_compose: bool = True, run_demo: bool = True) -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    if start_compose:
        print("Starting docker compose (detached)...")
        run_cmd(["docker", "compose", "-f", str(COMPOSE_FILE), "up", "--build", "-d"], check=True)
        ok = wait_for_container("aml-app", timeout=120)
        if not ok:
            print("Warning: aml-app not detected after timeout; continuing to run demo locally.", file=sys.stderr)

    if run_demo:
        print("Running end-to-end demo (python run_demo.py)")
        run_cmd([sys.executable, "run_demo.py"], cwd=str(ROOT), check=True)

    src = ROOT / "artifacts" / "reports" / "pipeline_summary.json"
    if src.exists():
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        dest = ARTIFACTS / f"pipeline_summary_auto_{ts}.json"
        shutil.copyfile(str(src), str(dest))
        print(f"Saved pipeline summary to: {dest}")
    else:
        print("No pipeline_summary.json found in artifacts/reports", file=sys.stderr)

    return 0


if __name__ == "__main__":
    main()

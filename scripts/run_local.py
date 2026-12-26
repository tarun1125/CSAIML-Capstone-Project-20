"""Runs the public page and the API on this computer, without Docker. Ctrl+C stops both.

    cp deploy.env.example deploy.env      # fill in the Atlas login and the model keys
    .venv-verify/bin/python scripts/run_local.py

Only this computer can open the page.
"""

import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
API, PAGE = 8000, 8501


def settings(path: Path) -> dict:
    from nl2mongo.atlas_env import load_env_file  # noqa: PLC0415

    if not path.exists():
        sys.exit("deploy.env is missing. Copy deploy.env.example to deploy.env and fill it in.")
    values = {k: v for k, v in load_env_file(path).items() if v}
    unfilled = [k for k, v in values.items() if k != "SERVICE_API_KEY" and v in ("example", "mongodb://mongo:27017")]
    if unfilled or "MONGODB_URI" not in values:
        sys.exit(f"deploy.env still needs a real value for: {', '.join(unfilled or ['MONGODB_URI'])}")
    return values


def main():
    values = settings(ROOT / "deploy.env")
    shared = {**os.environ, "SERVICE_API_KEY": secrets.token_hex(16)}  # new each time; nobody needs to know it
    run = [sys.executable, "-m"]
    started = []
    try:
        api = subprocess.Popen(
            [*run, "uvicorn", "--app-dir", "apps", "service.app:app", "--host", "127.0.0.1", "--port", str(API)],
            cwd=ROOT, env={**values, **shared, "PYTHONPATH": "src", "GENERATOR": "hosted", "RETRIEVER": "faiss",
                           "MONITORING_ENV": "local"})
        started.append(api)
        while True:
            if api.poll() is not None:
                sys.exit("The API stopped. The reason is in the lines above.")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{API}/healthz", timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        # The page gets no model key and no database login.
        page = subprocess.Popen(
            [*run, "streamlit", "run", "apps/demo/public.py", "--server.address", "127.0.0.1", "--server.port",
             str(PAGE), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env={**shared, "SERVICE_URL": f"http://127.0.0.1:{API}"})
        started.append(page)
        print(f"\nOpen http://localhost:{PAGE}   (Ctrl+C stops everything)\n", flush=True)
        while all(p.poll() is None for p in started):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in started:
            p.terminate()
        for p in started:
            p.wait()


if __name__ == "__main__":
    main()

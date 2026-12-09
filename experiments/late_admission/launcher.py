"""Set up the experiment environment and run one workflow per checkout."""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
import subprocess
import sys
import venv

from .catalog import OUTPUT, ROOT

WORKFLOW = "experiments.late_admission.workflow"


@contextmanager
def checkout_lock(output=None):
    output = OUTPUT if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".workflow.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                from msvcrt import LK_NBLCK, locking
                if lock.tell() == 0:
                    lock.write(b"\0")
                    lock.flush()
                lock.seek(0)
                locking(lock.fileno(), LK_NBLCK, 1)
            else:
                from fcntl import LOCK_EX, LOCK_NB, flock
                flock(lock, LOCK_EX | LOCK_NB)
        except OSError as error:
            raise RuntimeError("An experiment workflow is already running in this checkout.") from error
        yield  # Closing the descriptor releases the lock, including on failure.


def run_logged(command, stream):
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            return process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
            raise


def main(args, *, workflow=WORKFLOW, output=OUTPUT, environment=None):
    if any(arg in ("--dry-run", "--help", "-h") for arg in args):
        return subprocess.call([sys.executable, "-B", "-m", workflow, *args], cwd=ROOT)
    env = ROOT / ".venv" if environment is None else environment
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    requirements = ROOT / "requirements.txt"
    version = next(line.split("==")[1] for line in requirements.read_text().splitlines()
                   if line.startswith("ortools=="))
    with checkout_lock(output):
        logs = output / "details/launcher-logs"
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = logs / f"{args[0]}-{stamp}-{os.getpid()}.log"
        print(f"Workflow log  {log_path}", flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            if not python.is_file():
                venv.EnvBuilder(with_pip=True).create(env)
            check = 'import sys; from ortools.sat.python import cp_model; from importlib.metadata import version; sys.exit(version("ortools") != sys.argv[1])'
            if subprocess.call([str(python), "-B", "-c", check, version], cwd=ROOT):
                if run_logged([str(python), "-m", "pip", "install", "-r", str(requirements)], log):
                    return 1
            return run_logged([str(python), "-u", "-B", "-m", workflow, *args], log)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, RuntimeError) as error:
        sys.exit(f"Experiment launcher: {error}")

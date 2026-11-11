"""Run a chain of MS2 phases as separate, resumable subprocesses.

Meant to be launched detached (so it survives the controlling terminal/session), e.g. on Windows:
  Start-Process -WindowStyle Hidden .venv\\Scripts\\python.exe -ArgumentList experiments\\ms2_pipeline.py,--chain,synthetic

Chains:
  synthetic  configs/ms2_synthetic.yaml: tune, sanity, noise, grid
  kuairec    configs/ms2_kuairec.yaml:   tune, sanity, noise, grid
  analyze    experiments/ms2_analyze.py
Every phase skips work already recorded, so re-launching a chain resumes it.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CHAINS = {
    "synthetic": ("configs/ms2_synthetic.yaml", ["tune", "sanity", "noise", "grid"]),
    "kuairec": ("configs/ms2_kuairec.yaml", ["tune", "sanity", "noise", "grid"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True, choices=list(CHAINS) + ["analyze"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--phases", nargs="*")
    ap.add_argument("--after-pid", type=int, default=None, help="wait until this process exits first")
    ap.add_argument("--then-analyze", action="store_true")
    args = ap.parse_args()
    if args.after_pid:
        import ctypes
        SYNCHRONIZE = 0x00100000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, args.after_pid) if os.name == "nt" else None
        if h:
            ctypes.windll.kernel32.WaitForSingleObject(h, 0xFFFFFFFF)
            ctypes.windll.kernel32.CloseHandle(h)
    out = ROOT / "results" / "ms2"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / f"pipeline_{args.chain}.log", "a", encoding="utf-8")
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}

    def say(msg):
        log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        log.flush()

    say(f"=== chain {args.chain} start (pid {os.getpid()})")
    if args.chain == "analyze":
        steps = [[PY, "experiments/ms2_analyze.py", "--res", "results/ms2"]]
    else:
        cfg, phases = CHAINS[args.chain]
        phases = args.phases or phases
        steps = []
        for ph in phases:
            cmd = [PY, "experiments/ms2_run.py", "--config", cfg, "--phase", ph]
            if args.workers:
                cmd += ["--workers", str(args.workers)]
            steps.append(cmd)
        if args.then_analyze:
            steps.append([PY, "experiments/ms2_analyze.py", "--res", "results/ms2"])
    for cmd in steps:
        say("run: " + " ".join(cmd[1:]))
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        say(f"exit {rc} after {time.time() - t0:.0f}s")
        if rc != 0:
            say("=== chain stopped on error")
            sys.exit(rc)
    say(f"=== chain {args.chain} done")


if __name__ == "__main__":
    main()

"""Run one Mainframe DeepSeek process with an independent Linux temperature guard.

The engine normally paces work at 77 C. This process also watches edge, junction
and memory temperatures during model loading, vision, prompts and generation.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


PACE = 77
CUTOFF = 90
INTERVAL = 0.1
REQUIRED = {"edge", "junction", "mem"}


def sensors(root=Path("/sys/class/drm")):
    devices = []
    for folder in root.glob("card[0-9]*/device/hwmon/hwmon*"):
        if (folder / "name").read_text().strip() != "amdgpu":
            continue
        labels = {p.read_text().strip(): p.with_name(p.name.replace("_label", "_input"))
                  for p in folder.glob("temp*_label")}
        devices.append(labels)
    if len(devices) != 1 or not REQUIRED <= devices[0].keys():
        raise RuntimeError("expected one AMD GPU with edge, junction and mem sensors")
    return {key: devices[0][key] for key in sorted(REQUIRED)}


def read(paths):
    readings = {k: int(p.read_text()) / 1000 for k, p in paths.items()}
    if any(not 0 < t <= 150 for t in readings.values()):
        raise ValueError(f"unusable temperature reading {readings}")
    return readings


def launch(command, env):
    # This guard is single-threaded. On Linux, also stop a GPU child if
    # the guard itself disappears before it can run its cleanup handler.
    bind = None
    if sys.platform == "linux":
        import ctypes
        prctl = ctypes.CDLL(None).prctl
        parent = os.getpid()

        def bind():
            PR_SET_PDEATHSIG = 1
            if prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
                os._exit(125)

    return subprocess.Popen(command, env=env, start_new_session=True, preexec_fn=bind)


def run(command, paths, report=None, pace=PACE):
    if pace not in range(70, PACE + 1):
        raise ValueError(f"expected a pacing target between 70 and {PACE} C")
    start = time.monotonic()
    peaks = dict.fromkeys(paths, 0)
    n = 0
    process = None
    reason = None
    stopped = None

    def request_stop(signum, _frame):
        nonlocal stopped
        stopped = signum

    def sample():
        nonlocal n
        values = read(paths)
        n += 1
        for label, value in values.items():
            peaks[label] = max(peaks[label], value)
        if max(values.values()) >= CUTOFF:
            raise RuntimeError(f"GPU temperature reached the {CUTOFF} C cutoff {values}")

    handlers = {s: signal.signal(s, request_stop)
                for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        sample()
        if stopped is None:
            env = dict(os.environ, PYROCLAST_HOTSPOT_C=str(pace))
            process = launch(command, env)
            while process.poll() is None and stopped is None:
                sample()
                try:
                    process.wait(timeout=INTERVAL)
                except subprocess.TimeoutExpired:
                    pass
            sample()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        reason = str(error)
    finally:
        if process is not None and process.poll() is None:
            # Stop the child we launched, including on loss of a sensor.
            if reason:
                process.kill()
            else:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for s, old in handlers.items():
            signal.signal(s, old)
        summary = dict(peak_c=peaks, samples=n, elapsed_s=round(time.monotonic()-start, 3),
                       target_c=pace, cutoff_c=CUTOFF, error=reason, signal=stopped,
                       child_status=None if process is None else process.returncode)
        line = json.dumps(summary, sort_keys=True)
        print("GPU guard", line, file=sys.stderr, flush=True)
        if report:
            with report.open("x") as out:
                print(line, file=out)
    if reason:
        return 2
    if stopped is not None:
        return 128 + stopped
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-c", type=int, default=PACE, choices=range(70, PACE + 1),
                        help="Use a lower engine pacing target. The cutoff stays at 90 C.")
    parser.add_argument("--report", type=Path, help="New file for peak temperatures and exit status")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd or Path(cmd[0]).name != "pyroclast":
        parser.error("pass -- /path/to/pyroclast and its arguments")
    if args.report and args.report.exists():
        parser.error("the report file already exists")
    return run(cmd, sensors(), args.report, args.target_c)


if __name__ == "__main__":
    sys.exit(main())

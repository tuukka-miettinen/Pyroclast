"""Temporarily use the 1M context on Mainframe. Run in the service checkout.

Without --start, only check readiness. With --start, leave this terminal
open until your job finishes. Ctrl+C restores the normal user service.
"""
import argparse
import fcntl
import http.client
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

NORMAL, LARGE = 524288, 1048576
UNIT = "pyroclast.service"
PORTS = (8083, 8082)
OPTIONS = ("PYROCLAST_EXPERT_PROFILE", "PYROCLAST_HOTSPOT_C", "PYROCLAST_HUGEPAGES", "PYROCLAST_PARALLEL")


def get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        if reply.status != 200:
            raise OSError(f"{port}{path} returned {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def ready(ctx):
    for port in PORTS:
        health = get(port, "/health")
        if (health.get("arch"), health.get("status"), health.get("max_ctx")) != ("nemochonk", "ok", ctx):
            return False
        if get(port, "/props").get("total_slots") != 8:
            return False
    return True


def idle():
    stats = get(PORTS[0], "/stats")
    return not any(stats[k] for k in ("active", "running", "decoding", "paused", "kv_reserved_tokens")) \
        and not get(PORTS[0], "/status")["queued"]


def require_engine(pid):
    ps = subprocess.run(["pgrep", "-x", "pyroclast"], capture_output=True, text=True, start_new_session=True)
    if ps.returncode not in (0, 1) or ps.stdout.split() != ([] if pid is None else [str(pid)]):
        raise RuntimeError("Unexpected engine process. Check 'pgrep -ax pyroclast' before starting a model.")


def property_of_unit(key):
    return subprocess.check_output(["systemctl", "--user", "show", UNIT, "-p", key, "--value"],
                                   text=True, start_new_session=True).strip()


def large_args(args):
    # No shell expansion. Take the live process's actual arguments, including
    # Tailscale host checks, and replace only the normal context size.
    if args[:1] != ["serve"] or args.count("--ctx") != 1 or args.count("--port") != 1:
        raise RuntimeError("Expected the Mainframe serve command with --ctx and --port")
    ctx, port = args.index("--ctx") + 1, args.index("--port") + 1
    if args[ctx:ctx+1] != [str(NORMAL)] or args[port:port+1] != ["8083,8082"]:
        raise RuntimeError("Expected --ctx 524288 --port 8083,8082")
    return [*args[:ctx], str(LARGE), *args[ctx+1:]]


def launch_settings(pid):
    proc = Path("/proc") / str(pid)
    exe = Path("target/release/pyroclast")
    if not (proc / "exe").samefile(exe) or not (proc / "cwd").samefile(Path.cwd()):
        raise RuntimeError("Run from the checkout used by the active pyroclast.service")
    command = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    args = large_args([os.fsdecode(arg) for arg in command[1:]])
    options = dict(item.split("=", 1) for item in shlex.split(property_of_unit("Environment"))
                   if item.partition("=")[0] in OPTIONS)
    if not all(options.get(k) for k in OPTIONS) or options["PYROCLAST_PARALLEL"] != "8":
        raise RuntimeError("Expected Mainframe's parallel, hotspot, huge page and expert profile settings")
    if not Path(options["PYROCLAST_EXPERT_PROFILE"]).is_file():
        raise RuntimeError("The configured expert profile is missing")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYROCLAST_")}
    return ["tools/run-linux.sh", *args], {**env, **options}


def wait_ready(ctx, child=None, cancelled=None):
    until = time.monotonic() + 180
    while time.monotonic() < until:
        if cancelled is not None and cancelled():
            return False
        if child is not None and child.poll() is not None:
            raise RuntimeError("The 1M server exited during startup")
        try:
            if ready(ctx):
                require_engine(child.pid if child is not None else int(property_of_unit("MainPID")))
                return True
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            pass  # The HTTP listener may still be loading the model.
        time.sleep(1)
    raise RuntimeError(f"No healthy service with {ctx} context on both ports within three minutes")


def session(command, env):
    child = None
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    # Defer signals across the handover. The child is in its own session,
    # so a terminal interrupt cannot leave the two engines overlapping.
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    try:
        subprocess.run(["systemctl", "--user", "stop", UNIT], check=True, start_new_session=True)
        require_engine(None)
        if stopping:
            return
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        if not wait_ready(LARGE, child, lambda: stopping):
            return
        print("1M ready on 8083 and 8082. Press Ctrl+C after your job to restore 524K.", flush=True)
        while child.poll() is None:
            if stopping:
                # A timeout while a large request is running cannot tell
                # us whether it is safe to terminate the model.
                try:
                    if idle():
                        return
                except (OSError, http.client.HTTPException, json.JSONDecodeError):
                    pass
            time.sleep(0.5)
        raise RuntimeError("The 1M server exited unexpectedly")
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        require_engine(None)
        subprocess.run(["systemctl", "--user", "start", UNIT], check=True, start_new_session=True)
        wait_ready(NORMAL)
        print("Restored the 524288-token service on 8083 and 8082.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true", help="Run the temporary 1M session")
    args = parser.parse_args()
    with (Path(os.environ["XDG_RUNTIME_DIR"]) / "pyroclast-pi-1m.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A context change or benchmark already holds the lock") from None
        pid = int(property_of_unit("MainPID"))
        require_engine(pid)
        command, env = launch_settings(pid)
        for i in range(3 if args.start else 1):
            if i:
                time.sleep(1)
            if not ready(NORMAL) or not idle():
                raise RuntimeError("Expected the normal idle eight-slot NemoChonk service. Retry later.")
        require_engine(pid)
        if args.start:
            session(command, env)
        else:
            print("Ready. Use --start to temporarily switch to 1048576 tokens.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
        raise SystemExit(str(e))

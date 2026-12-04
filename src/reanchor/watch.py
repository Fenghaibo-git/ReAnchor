"""Independent training watchdog; observes, audits recovery points, never restarts."""
import argparse
import os
import time
from pathlib import Path
from .common import atomic_json, read_json


def alive(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split()
        return stat[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    while True:
        heartbeat = args.output / "heartbeat.json"
        progress = read_json(heartbeat) if heartbeat.is_file() else {}
        running = alive(args.pid)
        state = "owner_alive" if time.time() - progress.get("time", 0) < 600 else "owner_alive_no_recent_progress"
        safe = None
        if not running:
            from .training.checkpoint_contract import audit_checkpoint
            for checkpoint in sorted((args.output / "checkpoints").glob("global_step_*"),
                                     key=lambda p: int(p.name.rsplit("_", 1)[1]), reverse=True):
                try:
                    audit_checkpoint(checkpoint)
                    safe = str(checkpoint)
                    break
                except (OSError, ValueError, KeyError, RuntimeError): continue
            state = "owner_exited_safe_checkpoint" if safe else "owner_exited_no_safe_checkpoint"
        atomic_json(args.output / "watchdog_state.json", {"time": time.time(), "owner_pid": args.pid,
                    "state": state, "progress": progress, "verified_safe_checkpoint": safe})
        if not running: return
        time.sleep(5)


if __name__ == "__main__": main()

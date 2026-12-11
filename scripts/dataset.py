#!/usr/bin/env python3
"""Start, inspect, or gracefully stop the resumable dataset producer.

Thin wrapper around `python -m solar_hc.corpus.run` (the corpus supervisor) for the
configs/corpus_10h.json run that writes data/training_10h. The supervisor runs detached
and holds data/training_10h/run.lock, which this script uses to find its PID.

    python3 scripts/dataset.py start            # launch (fails if the deadline has passed)
    python3 scripts/dataset.py resume --hours 4 # relaunch with 4 more wall-clock hours
    python3 scripts/dataset.py status           # summary.json counts and per-feeder progress
    python3 scripts/dataset.py stop             # SIGTERM; completed work is kept
"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / 'configs/corpus_10h.json'
ROOT = PROJECT / 'data/training_10h'


def running_pid():
    """Return the PID of a live supervisor, or None.

    If we can take the exclusive lock, nobody holds it and nothing is running; otherwise the
    lock file contains the holder's PID.
    """
    path = ROOT / 'run.lock'
    if not path.exists():
        return None
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            value = handle.read().strip()
            return int(value) if value else None
    return None


def main():
    """Dispatch the start / resume / status / stop subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['start', 'resume', 'status', 'stop'])
    parser.add_argument('--hours', type=float, help='Give a resumed run this many additional wall-clock hours')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    pid = running_pid()
    if args.command == 'status':
        print('RUNNING' if pid else 'NOT RUNNING', f'(PID {pid})' if pid else '')
        path = ROOT / 'summary.json'
        if path.exists():
            summary = json.loads(path.read_text())
            for key in ('run_status', 'updated_at', 'deadline_at', 'physical_feeders', 'graphs', 'valid_labels',
                        'physical_feeders_by_region', 'scenarios', 'split_counts', 'train_val_test_available'):
                print(f'{key}: {summary[key]}')
        if pid:
            state_path = ROOT / 'run_state.json'
            if state_path.exists():
                state = json.loads(state_path.read_text())
                for feeder, job in state['jobs'].items():
                    progress_path = ROOT / 'jobs' / feeder / 'progress.json'
                    if job['status'] == 'running' and progress_path.exists():
                        p = json.loads(progress_path.read_text())
                        print(feeder, p['stage'], p.get('scenario', ''), p.get('slot', ''))
        print('Log:', ROOT / 'supervisor.log')
        return
    if args.command == 'stop':
        if pid:
            os.kill(pid, signal.SIGTERM)
            print('Stop requested. Completed graphs and partial labels are preserved.')
        else:
            print('Already stopped.')
        return
    if pid:
        print(f'Already running (PID {pid}).')
        return
    if args.hours is not None and args.hours <= 0:
        parser.error('--hours must be positive')
    state_path = ROOT / 'run_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else json.loads(CONFIG.read_text())
    if args.hours is None and datetime.fromisoformat(state['deadline_at']).timestamp() <= time.time():
        parser.error('The deadline has passed; use resume --hours 10 (or another budget).')
    command = [str(PROJECT / '.venv/bin/python'), '-m', 'solar_hc.corpus.run', '--config', str(CONFIG)]
    if args.hours is not None:
        command.extend(['--hours', str(args.hours)])
    with (ROOT / 'supervisor.log').open('a') as log:
        child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(2)
    if child.poll() is not None:
        print((ROOT / 'supervisor.log').read_text()[-4000:], file=sys.stderr)
        raise SystemExit(child.returncode or 1)
    print(f'Dataset producer started (PID {child.pid}).')
    print('Status: python3 scripts/dataset.py status')
    print('Log:', ROOT / 'supervisor.log')


if __name__ == '__main__':
    main()

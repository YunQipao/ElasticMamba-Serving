"""Run one checkpoint-bound performance process with explicit contention receipts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

def emit(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False)+'\n')
    temporary.replace(path)


def inventory():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=8)
    if result.returncode:
        raise RuntimeError('GPU context inventory failed')
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        _, memory = line.split(',', 1)
        rows.append(int(memory.strip()) if memory.strip().isdigit() else None)
    return rows


def contexts():
    return len(inventory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--window-timeout-s', type=int, default=5400)
    parser.add_argument('--module', choices=('phase10_packed', 'phase11_packed'), default='phase10_packed')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command_args = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    if '--output' in command_args:
        raise ValueError('output is managed by the isolated-process wrapper')
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    windows = args.output_prefix.parent.parent/'windows'
    logs = args.output_prefix.parent.parent/'logs'
    windows.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic()+args.window_timeout_s
    for attempt in (1, 2):
        while contexts():
            if time.monotonic() >= deadline:
                emit(windows/(args.output_prefix.name+f'-attempt{attempt}-window.json'),
                     {'clean': False, 'reason': 'uncontended window unavailable', 'attempt': attempt})
                raise SystemExit(3)
            time.sleep(10)
        output = Path(str(args.output_prefix)+f'-attempt{attempt}.json')
        log = logs/(args.output_prefix.name+f'-attempt{attempt}.log')
        window = windows/(args.output_prefix.name+f'-attempt{attempt}-window.json')
        if output.exists() or window.exists() or log.exists():
            raise FileExistsError('never overwrite an existing timing attempt')
        start = time.perf_counter()
        with log.open('w') as stream:
            child = subprocess.Popen([sys.executable, '-m', 'elasticmamba.'+args.module,
                                      *command_args, '--output', str(output)], stdout=stream, stderr=subprocess.STDOUT)
            samples, memory_samples = [], []
            try:
                while child.poll() is None:
                    state = inventory()
                    samples.append(len(state))
                    if state and all(value is not None for value in state):
                        memory_samples.append(sum(state))
                    time.sleep(2)
                code = child.wait()
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=30)
                raise
        row = json.loads(output.read_text()) if output.is_file() else {}
        clean = bool(code == 0 and row.get('passed') and row.get('benchmark', {}).get('graph_pass')
                     and samples and max(samples) == 1)
        emit(window, {'attempt': attempt, 'exit_code': code, 'process_wall_s': time.perf_counter()-start,
                      'samples': len(samples), 'maximum_observed_cuda_contexts': max(samples, default=0),
                      'sampled_compute_context_memory_peak_MiB': max(memory_samples, default=None),
                      'clean': clean, 'passed_fp32': row.get('passed', False),
                      'checkpoint_sha256': row.get('checkpoint_sha256'),
                      'quality_sha256': row.get('quality_sha256'),
                      'scope': 'two-second driver observations; memory attributed to this subprocess only in a clean single-context window; sampled VRAM peak is a lower bound; no external termination or exclusive-time claim'})
        if clean or code or not row.get('passed'):
            return
        # Retain a contended attempt and retry once in a new quiet window.


if __name__ == '__main__':
    main()

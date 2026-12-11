"""Deduplicate GPU-designated process wall clocks, excluding admission waits."""
import argparse
from datetime import datetime
import json
from pathlib import Path


def seconds(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def union_length(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError('negative process interval')
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end-start for start, end in merged)


def summarize(root):
    output = {}
    for job in sorted(p for p in root.iterdir() if p.is_dir()):
        lower, upper, starts, interrupted = [], [], {}, []
        path = job/'run-status.json'
        if path.exists():
            status = json.loads(path.read_text())
            for event in status['events']:
                if len(event) >= 3 and event[0] == 'START':
                    starts[event[1]] = seconds(event[2])
                elif len(event) >= 4 and event[0] == 'END':
                    start = starts.pop(event[1], None)
                    if start is not None and not event[1].startswith('formal-'):
                        lower.append((start, seconds(event[3])))
                        upper.append((start, seconds(event[3])))
            if any(e and e[0].startswith('STOPPED_') for e in status['events']):
                interrupted = [{'stage': label, 'approximate_s': max(0, status['last_status_epoch']-start),
                                'scope': 'status-file modification time, approximate only; not added to exact interval sum'}
                               for label, start in starts.items()]
        path = job/'370/designated-process-observations.json'
        observations = json.loads(path.read_text())['processes'] if path.exists() else []
        running = 0
        for row in observations:
            # Formal child costs have exact isolated-window durations below.
            # Their wrapper START/END contains possible admission waits.
            if job.name in ('perfproof', 'softperf', 'cacheperf', 'softcompat') and row['module'].endswith('phase11_packed'):
                continue
            start, last = row['process_started_epoch'], row['last_observed_epoch']
            lower.append((start, last))
            upper.append((start, row.get('exited_by_epoch', last)))
            running += int(row['currently_running'])
        windows = [json.loads(p.read_text()) for p in (job/'370/windows').glob('*.json')]
        formal_s = sum(row.get('process_wall_s', 0) for row in windows)
        output[job.name] = {
            'observed_process_wall_lower_s': union_length(lower)+formal_s,
            'observed_process_wall_upper_s': union_length(upper)+formal_s,
            'formal_child_wall_s': formal_s, 'formal_child_receipts': len(windows),
            'observed_python_processes': len(observations), 'currently_observed_running': running,
            'interrupted_approximate': interrupted,
        }
    return {'jobs': output,
            'cumulative_observed_process_hours_lower': sum(r['observed_process_wall_lower_s'] for r in output.values())/3600,
            'cumulative_observed_process_hours_upper': sum(r['observed_process_wall_upper_s'] for r in output.values())/3600,
            'interrupted_approximate_hours_separate': sum(x['approximate_s'] for r in output.values()
                                                        for x in r['interrupted_approximate'])/3600,
            'scope': 'Union of sequential per-job stage and Python subprocess clocks, excluding timeout parents and formal admission waits. Observer exits are bracketed by samples. Unobserved subprocesses are not reconstructed; interrupted approximations are separate. Process wall includes CPU and contention, is not exclusive GPU time, and is not summed as calendar wall.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.records), indent=2)+'\n')


if __name__ == '__main__':
    main()

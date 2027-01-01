"""Finite sequential existing P0 probes; no training, no parallel controllers."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / 'runs/roll_hold_calibration_001'
    output.mkdir(exist_ok=False)
    # Counterbalanced ordering. These thresholds release on the next/second
    # 50ms observation; the measured OS/actuator intervals are the evidence.
    order = [.04, .09, .09, .04, .09, .04, .04, .09]
    records = []
    for index, duration in enumerate(order, 1):
        if (ROOT / 'runs/STOP').exists():
            break
        name = f'roll_hold_cal_001_{index:02d}'
        command = [str(ROOT / '.venv/Scripts/python.exe'), '-X', 'utf8',
            str(ROOT / 'scripts/run_p0_pair.py'), '--name', name,
            '--local', 'pulse', '--remote', 'release', '--tactic', '1',
            '--direction', '1', '--direction-hold-s', str(duration),
            '--seconds', '2.2', '--capture', '--os-key-trace']
        with (output / f'{index:02d}_coordinator.log').open('w', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=65)
        item = dict(trial=index, hold_threshold_s=duration, source=f'runs/p0/{name}',
                    exit_code=result.returncode, training=False)
        records.append(item)
        (output / 'progress.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
        print(json.dumps(item), flush=True)
        if result.returncode:
            break
    return int(any(item['exit_code'] for item in records))


if __name__ == '__main__':
    raise SystemExit(main())

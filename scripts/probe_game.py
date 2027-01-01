"""Bounded read-only game probe; safe to launch through the existing node."""
from pathlib import Path
import argparse
import ctypes
import json
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs/takeover/game_probe')
    parser.add_argument('--seconds', type=float, default=5.0)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    reader = EldenRingMemoryReader(trusted_initial_full_slots=())
    reader.configure_policy_signal_slots(0, 1)
    reader.configure_action_modifier_signal_slots(0, 1)
    rows, read_ms, intervals = [], [], []
    start = time.perf_counter()
    deadline = start
    try:
        while time.perf_counter() - start < args.seconds:
            t0 = time.perf_counter()
            slots = []
            for slot in (0, 1):
                s0 = time.perf_counter()
                value = reader.read_slot(slot).to_dict()
                value.update(sample_started=s0, sample_ended=time.perf_counter())
                slots.append(value)
            t1 = time.perf_counter()
            rows.append(dict(wall_time=time.time(), monotonic=t0, read_end=t1, slots=slots))
            read_ms.append((t1-t0)*1000)
            if len(rows)>1:
                intervals.append((t0-rows[-2]['monotonic'])*1000)
            deadline += .05
            if deadline < t1:
                deadline = t1  # no fabricated catch-up samples
            time.sleep(max(0, deadline-time.perf_counter()))
    finally:
        reader.close()
    with (out/'samples.jsonl').open('w',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    def stats(values):
        values=sorted(values)
        return dict(median=statistics.median(values),p95=values[int((len(values)-1)*.95)],max=max(values)) if values else {}
    result=dict(kind='read_only_no_input',hostname=platform.node(),python=sys.version,
                admin=bool(ctypes.windll.shell32.IsUserAnAdmin()),samples=len(rows),
                duration_s=time.perf_counter()-start,read_ms=stats(read_ms),period_ms=stats(intervals),
                valid_counts={str(i):sum(r['slots'][i]['valid'] for r in rows) for i in (0,1)},
                first=rows[0] if rows else None,last=rows[-1] if rows else None)
    if args.capture:
        try:
            import cv2
            from pvpbot.capture.screen import BetterCamWindowCapture,find_window
            window=find_window()
            capture=BetterCamWindowCapture(window)
            try:
                t0=time.perf_counter()
                frame=capture.grab()
                result['capture']=dict(start=t0,end=time.perf_counter(),title=window.title,
                                       shape=list(frame.shape),backend=capture.backend)
                cv2.imwrite(str(out/'game.png'),frame)
            finally:
                capture.close()
        except Exception as exc:
            result['capture_error']=repr(exc)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()

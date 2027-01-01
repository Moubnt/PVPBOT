"""Bounded, read-only memory sampling with/without isolated game capture."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.live_io import GameRecorder,LiveSampler


def quantiles(values):
    ordered=sorted(values)
    def at(q):
        index=(len(ordered)-1)*q;lower=int(index);fraction=index-lower
        return ordered[lower]*(1-fraction)+ordered[min(lower+1,len(ordered)-1)]*fraction
    return dict(median=at(.5),p95=at(.95),p99=at(.99),max=max(ordered)) if ordered else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/video_process_audit')
    parser.add_argument('--seconds',type=float,default=5)
    args=parser.parse_args()
    if not 1<=args.seconds<=30:parser.error('seconds must be in [1, 30]')
    args.output.mkdir(parents=True,exist_ok=True)
    result=dict(read_only=True,requested_seconds_per_condition=args.seconds,conditions={})
    for capture in (False,True):
        name='with_capture' if capture else 'without_capture';output=args.output/name
        if output.exists():raise FileExistsError(f'Preserve evidence; choose a new output directory: {output}')
        sampler=LiveSampler(output);video=GameRecorder(output,sampler) if capture else None
        rows=[];start=None;end=None
        try:
            row=sampler.start()
            if video:video.start()
            start=time.perf_counter();deadline=start+args.seconds
            while time.perf_counter()<deadline:
                row=sampler.wait_next(row['sequence'],timeout=1)
                if start<=row['monotonic']<deadline:rows.append(row)
            end=time.perf_counter()
        finally:
            close_started=time.perf_counter()
            if video:video.close()
            sampler.close();close_s=time.perf_counter()-close_started
        frames=[] if not video else [json.loads(line) for line in (output/'video_index.jsonl').read_text().splitlines()]
        result['conditions'][name]=dict(samples=len(rows),start=start,end=end,
            read_ms=quantiles([(row['read_ended']-row['monotonic'])*1000 for row in rows]),
            interval_ms=quantiles([row['interval_s']*1000 for row in rows if row['interval_s'] is not None]),
            external_gaps=sum(row['external_gap'] for row in rows),valid_pairs=sum(all(slot['valid'] for slot in row['slots']) for row in rows),
            sampler_error=sampler.error,video_error=None if video is None else video.error,
            video_returncode=None if video is None else video.returncode,
            close_method=None if video is None else video.close_method,close_s=close_s,
            video_frames=len(frames),aligned_video_frames=sum(frame['observation_sequence'] is not None for frame in frames),
            capture_age_ms=quantiles([frame['capture_age_s']*1000 for frame in frames if frame['capture_age_s'] is not None]),
            observation_age_ms=quantiles([frame['observation_age_s']*1000 for frame in frames if frame['observation_age_s'] is not None]))
        print(json.dumps({name:result['conditions'][name]},indent=2),flush=True)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert all(condition['samples']>0 and not condition['sampler_error'] and not condition['video_error']
               for condition in result['conditions'].values())
    assert result['conditions']['with_capture']['video_returncode']==0


if __name__=='__main__':main()

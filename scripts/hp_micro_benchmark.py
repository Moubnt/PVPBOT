"""Bounded read-only HP/control sampling timing; no capture, input or nodes."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.live_io import LiveSampler


def percentiles(values):
    values=sorted(values)
    def at(q):
        index=q*(len(values)-1);base=int(index);fraction=index-base
        return values[base]*(1-fraction)+values[min(base+1,len(values)-1)]*fraction
    return dict(p50=at(.5),p95=at(.95),p99=at(.99),max=max(values),min=min(values)) if values else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/hp_micro_audit/read_only_001')
    parser.add_argument('--seconds',type=float,default=5)
    args=parser.parse_args()
    if not 1<=args.seconds<=15:parser.error('seconds must be in [1,15]')
    if args.output.exists():raise FileExistsError('choose a new output to preserve evidence')
    sampler=LiveSampler(args.output)
    try:
        row=sampler.start();started=time.perf_counter();cpu=time.process_time();rows=[]
        while time.perf_counter()-started<args.seconds:
            row=sampler.wait_next(row['sequence'],timeout=1);rows.append(row)
        ended=time.perf_counter();used=time.process_time()-cpu
    finally:sampler.close()
    raw=[json.loads(line) for line in (args.output/'hp_micro_samples.jsonl').read_text().splitlines()]
    micro=[r for r in raw if started<r['at']<=ended]
    summary=dict(read_only=True,capture=False,game_controls=False,start=started,end=ended,elapsed_s=ended-started,
        micro_samples=len(micro),actual_micro_hz=(len(micro)-1)/(micro[-1]['at']-micro[0]['at']),
        micro_interval_ms=percentiles([r['interval_s']*1000 for r in micro if r['interval_s'] is not None]),
        micro_read_ms=percentiles([r['read_duration_s']*1000 for r in micro]),
        micro_invalid_actor_samples=sum(not s['valid'] for r in micro for s in r['slots']),
        micro_source_error=sampler.hp_micro.error,control_samples=len(rows),
        control_read_ms=percentiles([(r['read_ended']-r['monotonic'])*1000 for r in rows]),
        control_interval_ms=percentiles([r['interval_s']*1000 for r in rows]),
        complete_control_micro_intervals=sum(r['hp_micro']['complete'] for r in rows),
        incomplete_reasons=[r['hp_micro']['reasons'] for r in rows if not r['hp_micro']['complete']],
        micro_endpoint_age_ms=percentiles([r['hp_micro']['end_age_s']*1000 for r in rows]),
        process_cpu_s=used,process_cpu_fraction_one_core=used/(ended-started),
        thread_stats=sampler.hp_micro.stats,
        conclusion='frequency/quality evidence only; no observed HP event does not prove death transients are captured')
    (args.output/'benchmark_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

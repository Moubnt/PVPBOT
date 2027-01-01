"""Offline diagnostic of sampled attack phases at actual HP debits in frozen exams."""
from bisect import bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json
import sys

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pvpbot2').is_dir())
sys.path.insert(0,str(ROOT))
from pvpbot2.frame_data import FrameData
from pvpbot2 import training_desk as desk

@lru_cache(None)
def frame_table():
    return FrameData.load()

@lru_cache(None)
def entry(key):
    return frame_table().describe(key)

def classify(clock):
    if not clock or not clock['observed']:return 'unknown',None
    e=entry(clock['internal_id'])
    phase=clock['elapsed_s']
    attacks=e['attack_windows']+e['bullet_spawn_windows']
    if not e['animation_known']:return 'unknown',None
    if not attacks:return 'no_listed_attack_window',None
    if phase<min(w['start_seconds'] for w in attacks):return 'attack_startup',None
    if phase<=max(w['end_seconds'] for w in attacks):return 'attack_or_between_segments',None
    windows=[w['regular'] for w in e['cancels'] if w['kind']=='Dodge' and w['regular']]
    roll=any(w['start_seconds']<=phase<=w['end_seconds'] for w in windows) if windows else None
    return 'after_last_attack_window',roll

def audit(run):
    episodes=defaultdict(dict)
    events=defaultdict(list)
    cfg=desk.read(run/'configuration.json')
    results={}
    for path in sorted((run/'evaluations').glob('*.json')):
        exam=desk.read(path)
        for panel in exam['results']:
            if panel['policy_kind']!='model':continue
            for row in panel['rows']:
                results.setdefault(row['episode_id'],dict(row,version=exam['policy_version'],exam_file=path.name))
    if not results:raise ValueError('no model exams')
    with (run/'transitions.jsonl').open(encoding='utf8') as file:
        for line in file:
            row=json.loads(line)
            if row.get('event')!='transition':continue
            if row['before']['episode_id'] not in results:continue
            for frame in (row['before'],row['after']):
                key=frame['episode_id']
                episodes[key][frame['sample_id']]=frame
            events[key].extend(h for h in row['hp_events'] if
                               (h['actor'],h['kind'],h['scope'])==('self','damage','combat'))
    output=[]
    for game in results.values():
        key=game['episode_id']
        samples=sorted(episodes[key].values(),key=lambda x:x['sampled_at'])
        times=[x['sampled_at'] for x in samples]
        cases=[]
        for h in events[key]:
            i=bisect_right(times,h['interval_start'])-1
            frame=samples[i] if i>=0 else None
            def reliable(f):return f['valid'] and not f['external_gap']
            clock=None
            if frame and reliable(frame) and h['interval_start']-times[i]<=.1:
                clock=frame['self_animation_clock']
            label,roll=classify(clock)
            onset=None
            if clock and frame['enemy_animation_clock']['observed']:
                j=i
                while j>0:
                    previous=samples[j-1];now=samples[j]
                    a,b=previous['enemy_animation_clock'],now['enemy_animation_clock']
                    if not (reliable(previous) and a['observed'] and times[j]-times[j-1]<=.1):break
                    if (a['internal_id']!=b['internal_id'] or a['elapsed_s']>b['elapsed_s']+.01):
                        if classify(b)[0]=='attack_startup':
                            onset=classify(now['self_animation_clock'])[0]
                        break
                    j-=1
            followup=None
            if label=='attack_startup':
                j=i
                while j>0:
                    previous=samples[j-1];now=samples[j]
                    a,b=previous['self_animation_clock'],now['self_animation_clock']
                    if not (reliable(previous) and a['observed'] and times[j]-times[j-1]<=.1):break
                    if a['internal_id']!=b['internal_id'] or a['elapsed_s']>b['elapsed_s']+.01:
                        followup=classify(a)[0]
                        break
                    j-=1
            cases.append(dict(amount=h['amount'],timestamp=h['interval_start'],own_phase=label,
                              phase_immediately_before_this_startup=followup,
                              regular_dodge_cancel_open=roll,own_phase_at_visible_enemy_attack_start=onset,
                              animation=clock['internal_id'] if clock and clock['observed'] else None))
        accounted=sum(h['amount'] for h in cases)
        expected=game['actual_metrics']['damage_taken']
        output.append(dict(episode=key,version=game['version'],exam_file=game['exam_file'],
                           outcome=game['actual_metrics']['outcome'],complete=(accounted==expected),
                           accounted_hp=accounted,scored_hp=expected,hits=cases))
    desk.save(run/'recovery_audit.json',dict(games=output,maximum_observation_age_seconds=.1,
              opponent_sha=(cfg.get('frozen_model_opponent') or {}).get('manifest_sha256'),
              definition='Past last melee/spawn window in same animation; cancel uses regular-load Dodge table only. Enemy visible animation is not causal proof.'))
    for group in ('loss','win'):
        subset=[h for game in output if game['complete'] and game['outcome']==group for h in game['hits']]
        rec=[h for h in subset if h['own_phase']=='after_last_attack_window']
        print(group,len(subset),len(rec),sum(h['amount'] for h in rec),sum(h['amount'] for h in subset),
              Counter(h['regular_dodge_cancel_open'] for h in rec),Counter(h['own_phase'] for h in subset),
              Counter(h['own_phase_at_visible_enemy_attack_start'] for h in subset),
              Counter(h['phase_immediately_before_this_startup'] for h in subset if h['own_phase']=='attack_startup'))


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(strict=True))

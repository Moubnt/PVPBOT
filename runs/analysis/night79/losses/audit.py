"""Read-only audit of unilateral damage while both combatants are attacking."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TAE = 30
NEAR = .12
MAX_AGE = .06
FIRE = {884040000,884040001,884040005,884040006}
ENDINGS = {27033271,27033272,27033071,27033072}
LABELS = {27032000:"light1",27032010:"light2",27032020:"light3",
          27032030:"light4",27032040:"light5",27032050:"light6",
          27032300:"rolling",27032210:"running_heavy",27032200:"running_light"}
ID = re.compile(rb'"action_id":\s*"([^"]+)"')
SEQ = re.compile(rb'"sequence":\s*(\d+)')


def catalog():
    data = (ROOT/'data/frame_data/1.17/catalog.json.gz').read_bytes()
    entries = json.loads(gzip.decompress(data))['entries']
    windows = {}
    for key, item in entries.items():
        if not re.fullmatch(r'a\d{3}_\d{6}',key):
            continue
        anim = int(key[1:].replace('_',''))
        ranges = [(x['type'], *x['range']) for x in (item.get('events') or {}).get('activeFrames') or []
                  if x.get('type') in ('Attack','Bullet')]
        if ranges:
            windows[anim] = ranges
    return windows, hashlib.sha256(data).hexdigest()


@dataclass
class Frame:
    t: float
    seq: int
    action: dict
    anim: tuple
    phase: tuple
    speed: tuple
    valid: bool
    seg: list = field(default_factory=lambda: [None, None])
    distance: float | None = None
    actor_valid: bool = True


@dataclass
class Game:
    run: str
    ep: dict
    count: int = 0
    frames: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    resolved_attacks: int = 0
    clock_unknown: int = 0


def load_game_data(run):
    episodes = [json.loads(x) for x in (run/'episodes.jsonl').read_bytes().splitlines() if x.strip()]
    games = {ep['episode_id']: Game(run.name, ep) for ep in episodes if ep['terminal'] and not ep['truncated']}
    if not games:
        raise ValueError(f'{run}: no completed episodes')
    tail = Counter()
    for line in (run/'transitions.jsonl').open('rb'):
        if not line.strip():
            continue
        z = json.loads(line)
        if z['event'] != 'transition':
            continue
        b = z['before']
        g = games.get(b['episode_id'])
        if g is None:
            tail[b['episode_id']] += 1
            continue
        g.count += 1
        for settled in z.get('combat_preference_audit') or ():
            if settled['kind'] in ('light_whiff','attack_whiff') and settled['status']!='pending':
                g.resolved_attacks+=1
                g.clock_unknown+=int(settled['status']=='unknown' and settled.get('reason')=='unreliable_animation_clock')
        seq = int(b['sample_id'].rsplit(':',1)[1])
        for e in z['hp_events']:
            if e['scope'] != 'combat' or e['kind'] != 'damage':
                continue
            if e['actor'] not in ('self','enemy') or e['amount'] <= 0:
                raise ValueError(f'{run} invalid HP event at {seq}')
            g.hits.append(dict(who=int(e['actor']=='enemy'), hp=e['amount'], start=e['interval_start'],
                               t=e['interval_end'], source=e['source'], seq=seq))
        if z['round_phase']!='combat' and not any(
                e['scope']=='combat' and e['kind']=='damage' for e in z['hp_events']):
            continue
        clocks = [b[k+'_animation_clock'] or {} for k in ('self','enemy')]
        valid = b['valid'] and not b['external_gap'] and all(c.get('observed') for c in clocks)
        g.frames.append(Frame(b['sampled_at'],seq,z['action'],tuple(c.get('internal_id') for c in clocks),
                         tuple(round(c['elapsed_s']*TAE,3) if c.get('elapsed_s') is not None else None for c in clocks),
                         tuple(c.get('speed') for c in clocks),valid,
                         actor_valid=b['valid'] and not b['external_gap']))
    for g in games.values():
        if g.count != g.ep['steps'] or not g.frames:
            raise ValueError(f'{run} transition count mismatch: {g.count}/{g.ep["steps"]}')
        if any(sum(e['hp'] for e in g.hits if e['who']==i)!=g.ep[k] for i,k in enumerate(('damage_taken','damage_dealt'))):
            raise ValueError(f'{run} damage ledger mismatch in {g.ep["episode_id"]}')
    return list(games.values()), dict(tail)


def metadata(run, games):
    """Pair submitted actions with observed attacks. No nearest-button fallback."""
    actions = {f.action['action_id']: f for g in games for f in g.frames if f.action and
               len(f.action.get('sampled_action',()))==3 and f.action['sampled_action'][2]!=0}
    conf, masks, resets = {}, {}, {}
    eventfile = run/'events.jsonl'
    if eventfile.is_file():
        for line in eventfile.open('rb'):
            start = line[:84]
            if b'"full_tactic_decision"' not in start and b'tactic_confirmation"' not in start:
                continue
            m = ID.search(line[:512])
            if not m or (key:=m[1].decode()) not in actions:
                continue
            z=json.loads(line)
            if z['event'] in ('tactic_confirmation','full_tactic_confirmation'):
                c = z['record']
                if c['status'] in ('confirmed','attack_animation_confirmed') and c.get('result_clock'):
                    conf[key] = c
            else:
                if z.get('conditional_tactic_mask'):
                    masks[key] = z['conditional_tactic_mask']
                r = z.get('guard_reset_commitment') or {}
                if r.get('active') and r.get('guard_request_id') and z['action'][2]==2:
                    resets[key] = r['guard_request_id']
    pairs = defaultdict(list)
    for key, c in conf.items():
        pairs[c['result_clock']['animation_id']].append((c['observed_at'],key))
    seqs = {f.seq:f for f in actions.values()}
    samples = run/'learner/samples.jsonl'
    if samples.is_file():
        for line in samples.open('rb'):
            m=SEQ.search(line[:80])
            if m and (f:=seqs.get(int(m[1]))) is not None:
                s=json.loads(line)
                if len(s['slots']) < 2 or abs(s['read_ended']-f.t)>.01:
                    continue
                a,b=s['slots'][:2]
                if a['valid'] and b['valid'] and not s.get('external_gap'):
                    f.distance=round(math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z']),3)
    return actions, conf, pairs, masks, resets


def commitment(onset, ep, meta, windows, enemy_seg):
    actions, conf, pairs, masks, resets = meta
    known = [key for t,key in pairs.get(onset.anim[0],()) if abs(t-onset.t)<.010 and
             key.startswith(ep['episode_id']+':') and actions[key].t<=onset.t]
    if len(known)!=1:
        return None
    k = known[0]
    origin = resets.get(k,k)
    f = actions.get(origin)
    if not f or f.t > actions[k].t or not f.valid:
        return None
    a=f.action
    mask=masks.get(origin)
    if mask is None and a.get('action_dimensions') and len(a['action_dimensions'])==3:
        mask=a['actual_mask'][-a['action_dimensions'][-1]:]
    if not mask or not mask[a['sampled_action'][2]]:
        return None
    return dict(seq=f.seq, request_seq=actions[k].seq, since_start_s=round(f.t-ep['started_at'],4),
                anim=f.anim, phase=f.phase, distance_m=f.distance, choice=a['sampled_action'],
                available=[i for i,v in enumerate(mask) if v], can_wait=bool(mask[0]),
                can_roll=bool(mask[1]), guard_reset=origin!=k, enemy_attack=f.anim[1] in windows,
                same_enemy_attack=enemy_seg is not None and f.seg[1]==enemy_seg,
                mask_source='conditional' if origin in masks else 'actual',
                submitted_at_s=round(conf[k]['submitted_at']-ep['started_at'],4),
                observed_at_s=round(onset.t-ep['started_at'],4))


def segments(frames, windows):
    for j,f in enumerate(frames):
        prev=frames[j-1] if j else None
        for side in (0,1):
            if not f.valid or (f.anim[side] not in windows and f.anim[side] not in ENDINGS):
                continue
            contiguous=prev and prev.seg[side] is not None and 0<f.t-prev.t<=MAX_AGE
            same=contiguous and prev.anim[side]==f.anim[side] and not (
                f.phase[side] is not None and prev.phase[side] is not None and f.phase[side] < prev.phase[side]-.2)
            fire_release=contiguous and prev.anim[side] in (884040000,884040005) and f.anim[side] in (884040001,884040006)
            landing=contiguous and f.anim[side] in ENDINGS and 27033000<=prev.anim[side]<27033300
            # A single unavailable internal clock can split a continuous animation.
            # Join IDs only with matching elapsed progression across reliable samples.
            # Do not restore the missing frame or classify contacts in that frame.
            if j>=2 and prev.actor_valid and not prev.valid and f.phase[side] is not None:
                earlier=frames[j-2]
                if (earlier.seg[side] is not None and earlier.anim[side]==f.anim[side] and
                        prev.anim[side] in (None,f.anim[side]) and earlier.phase[side] is not None and
                        earlier.speed[side] and 0 < f.t-earlier.t <= .080 and
                        abs(f.phase[side]-earlier.phase[side]-TAE*(f.t-earlier.t)*earlier.speed[side])<=.60):
                    f.seg[side]=earlier.seg[side]
                    continue
            if f.anim[side] in ENDINGS and not landing:
                continue
            f.seg[side]=prev.seg[side] if same or fire_release or landing else j


def contacts(g):
    """Group components of one hit; keep simultaneous exchanges and different swings separate."""
    hits = []
    times = [f.t for f in g.frames]
    if any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError(f'{g.run}: non-monotone timestamps')
    for side in (0,1):
        prev=None
        for e in sorted((e for e in g.hits if e['who']==side),key=lambda e:e['t']):
            idx=bisect_right(times,e['t'])-1
            f=g.frames[idx] if idx>=0 else None
            fresh=f and f.valid and e['t']-f.t<=MAX_AGE and e['t']-e['start']<=MAX_AGE
            seg=tuple(f.seg) if fresh else (None,None)
            src=1-side
            if prev and e['t']-prev['t']<=.18 and ((e['source']=='terminal_settlement' and e['t']-prev['t']<=NEAR) or (
                    prev['seg'][src] is not None and seg[src]==prev['seg'][src] and
                    (g.frames[prev['idx']].anim[src] in FIRE or e['t']-prev['t']<.015))):
                prev['hp']+=e['hp']
                prev['parts'].append(e['seq'])
                continue
            prev=dict(e,idx=idx,seg=seg,parts=[e['seq']])
            hits.append(prev)
    return sorted(hits,key=lambda e:e['t'])


def phase_kind(f, hit, windows):
    """Use the complete plausible interval. Keep active and ambiguous boundary hits undecided."""
    a = f.anim[0]
    q = f.phase[0]
    speed=f.speed[0]
    if a in ENDINGS:
        return 'recovery'
    if q is None or speed is None or speed<=0 or a in FIRE or hit['source']=='terminal_settlement':
        return 'uncertain'
    ranges = [r for r in windows.get(a,()) if r[0]=='Attack']
    if not ranges:
        return 'uncertain'
    if q+TAE*(hit['t']-f.t)*speed+.5 < min(r[1] for r in ranges):
        return 'intercepted'
    if q+TAE*min(0,hit['start']-f.t)*speed-.5>=max(r[2] for r in ranges):
        return 'recovery'
    return 'uncertain'


def evaluate(g, windows, meta):
    segments(g.frames, windows)
    hits=contacts(g)
    events=[]
    for hit in hits:
        if hit['who']!=0:
            continue
        idx=hit['idx']
        seg=hit['seg']
        f=g.frames[idx] if idx>=0 else None
        overlap=None not in seg
        trade=[e for e in hits if e['who']==1 and (
            (seg[0] is not None and e['seg'][0]==seg[0]) or
            (abs(e['t']-hit['t'])<=NEAR and all(a==b or a is None or b is None for a,b in zip(seg,e['seg']))))]
        status='trade' if trade else ('one_sided' if overlap else 'other')
        decision=commitment(g.frames[seg[0]],g.ep,meta,windows,seg[1]) if seg[0] is not None else None
        kind=phase_kind(f,hit,windows) if status=='one_sided' else None
        events.append(dict(seq=hit['seq'], hp=hit['hp'], parts=hit['parts'], source=hit['source'],
                           at_s=round(hit['t']-g.ep['started_at'],4), overlap=overlap,
                           observation_seq=f.seq if f else None, anim=f.anim if f else None,
                           phase=f.phase if f else None,
                           onset=[g.frames[j].seq if j is not None else None for j in seg],
                           trade_seqs=[e['seq'] for e in trade],status=status,kind=kind,commitment=decision))
    eps=g.ep
    attack_counts=Counter(LABELS.get(f.anim[0],str(f.anim[0])) for j,f in enumerate(g.frames) if f.seg[0]==j)
    return dict(run=g.run, episode_id=eps['episode_id'], policy_version=eps['policy_version'],
                style=eps.get('opponent_style'), outcome=eps['outcome'],damage_taken=eps['damage_taken'],
                damage_dealt=eps['damage_dealt'], combat_s=round(g.frames[-1].t-g.frames[0].t,3),
                attacks=sum(attack_counts.values()), segments_by_action=dict(attack_counts),
                enemy_attacks=sum(f.seg[1]==j for j,f in enumerate(g.frames)),
                combat_frames=len(g.frames), invalid_frames=sum(not f.valid for f in g.frames),
                clock_unknown=g.clock_unknown,resolved_attacks=g.resolved_attacks,events=events)


def summarize(games):
    rows=[e for g in games for e in g['events']]
    losses=[e for e in rows if e['status']=='one_sided']
    decisions=[e['commitment'] for e in losses if e['commitment']]
    attacks=sum(g['attacks'] for g in games)
    kinds=Counter(e['kind'] for e in losses)
    by_action=Counter()
    for g in games:
        by_action.update(g['segments_by_action'])
    def label(e):
        return LABELS.get(e['anim'][0],str(e['anim'][0]))
    def count(rows):
        return dict(n=len(rows),hp=sum(e['hp'] for e in rows))
    return dict(games=len(games),damage_taken=sum(g['damage_taken'] for g in games),
                damage_dealt=sum(g['damage_dealt'] for g in games),attacks=attacks,
                invalid_frames=sum(g['invalid_frames'] for g in games),
                segments_by_action=dict(by_action), games_without_enemy_attacks=sum(not g['enemy_attacks'] for g in games),
                losses_by_kind={k:count([e for e in losses if e['kind']==k]) for k in ('recovery','intercepted','uncertain')},
                losses=len(losses),loss_hp=sum(e['hp'] for e in losses),
                intercepted=kinds['intercepted'],recovery=kinds['recovery'],uncertain=kinds['uncertain'],
                trades=sum(e['status']=='trade' for e in rows),
                contacts=len(rows),other=sum(e['status']=='other' for e in rows),
                can_wait=sum(c['can_wait'] for c in decisions),can_roll=sum(c['can_roll'] for c in decisions),
                enemy_attack_visible=sum(c['enemy_attack'] for c in decisions),
                same_enemy_attack_visible=sum(c['same_enemy_attack'] for c in decisions),
                same_enemy_attack_roll=sum(c['same_enemy_attack'] and c['can_roll'] for c in decisions),
                missing_commitment=len(losses)-len(decisions),
                losses_per_100_attacks=round(len(losses)*100/attacks,3) if attacks else None,
                by_action={k:count([e for e in losses if label(e)==k]) for k in sorted(set(map(label,losses)))},
                by_enemy={k:count([e for e in losses if e['anim'][1]==k]) for k in sorted({e['anim'][1] for e in losses})})


def audit(runs):
    windows,digest=catalog()
    all_games=[]
    sources=[]
    paths=[Path(p).resolve() for p in runs]
    if len(paths)!=len(set(paths)):
        raise ValueError("Duplicate run")
    for run in paths:
        close=json.loads((run/'journal_close.json').read_bytes())['transitions']
        if not close.get('file_closed') or close.get('error') or not (close['written']==close['enqueued']==close['flushed']):
            raise ValueError(f'{run} transition journal not closed cleanly')
        catalog_sha=json.loads((run/'configuration.json').read_bytes())['frame_data']['catalog']['sha256']
        if catalog_sha!=digest:
            raise ValueError(f'{run} frame data mismatch')
        games,tail=load_game_data(run)
        info=metadata(run,games)
        evaluated=[evaluate(g,windows,info) for g in games]
        for g in evaluated:
            g['summary']=summarize([g])
        all_games.extend(evaluated)
        sources.append(dict(run=run.name, skipped_steps=tail, summary=summarize(evaluated)))
    return dict(schema="attack_overlap_v1", catalog_sha256=digest,
                summary=summarize(all_games), runs=sources, games=all_games)


def main():
    if sys.platform=='win32':
        import psutil
        me=psutil.Process()
        me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        cpus=[i for i in me.cpu_affinity() if 12<=i<20]
        if cpus:
            me.cpu_affinity(cpus)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='+',type=Path)
    parser.add_argument('--out',help='Optional JSON basename in the audit directory')
    args=parser.parse_args()
    result=json.dumps(audit(args.run),ensure_ascii=True,allow_nan=False)
    if args.out:
        path=(HERE/args.out).resolve()
        if path.parent!=HERE or path.suffix.lower()!='.json':
            parser.error('--out must be a JSON file in the audit directory')
        path.write_text(result+'\n',encoding='utf-8')
    print(result)


if __name__=='__main__':
    main()

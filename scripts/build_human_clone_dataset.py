"""Replay recorded human observations through real masks; no device or network IO."""
from pathlib import Path
from copy import deepcopy
from collections import Counter, defaultdict
from types import SimpleNamespace
from bisect import bisect_right
from unittest.mock import patch
import argparse, hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'runs/analysis/full_tactics_001')]
from build_demonstrations import reset_replay, DIRECTION_FROM_HELD, apply_recorded_request
from pvpbot2.full_opponent_backend import backend_options
from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.local_game import LocalGame
from pvpbot2.partner import Partner
from audit_human_capture import physical_edge

KEYS = {'vk_87':'w','vk_65':'a','vk_83':'s','vk_68':'d','vk_32':'space',
        'mouse_left':'light','mouse_right':'guard','mouse_x2':'heavy','mouse_x1':'skill','vk_70':'jump'}
ROLL = {27110,27111,27112,27113}
LIGHT = {27032000,27032010,27032020,27032030,27032040,27032050,27032200,27032300,27032310,27032400}
HEAVY = {27032210,27033230,27033250}
TACTICS = {'light':2,'heavy':3,'skill':6,'guard':10,'jump':12}
FAMILIES = {'light':LIGHT,'heavy':HEAVY,'skill':{884040000,884040001},'jump':{10202000,10202010,10202030}}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):
    with Path(p).open(encoding='utf8') as f:
        return [json.loads(x) for x in f]
def forbid(*a,**kw): raise AssertionError('offline replay attempted device IO')

class HumanRuntime:
    row = None
    def snapshot(self): return deepcopy(self.row['input'])
    def observe_guard_reset_source(self,*a,**kw): return None
    def drain_guard_reset_results(self,*a,**kw): return []
    def observe_guard_roll_walk(self,*a,**kw): return None
    def observe_stop_light_observation(self,*a,**kw): return None
    def drain_stop_light_results(self,*a,**kw): return []
    def interrupt_tactics(self,*a,**kw):
        return dict(applied=False,input_after=self.snapshot(),reason='actual_human_input_not_released_by_replay')

def edges_for(raw, rows, round_id):
    times = [r['read_ended'] for r in rows]; edges=[]; held=set()
    for e in raw:
        edge=physical_edge(e)
        if edge is None: continue
        key,down=edge
        if down and key in held: continue
        if down: held.add(key)
        else: held.discard(key)
        if e.get('round')!=round_id or e.get('phase')!='human_combat': continue
        i=bisect_right(times,e['at'])-1
        if i<0 or i>=len(rows)-1 or not 0<=e['at']-times[i]<=.05: continue
        edges.append(dict(key=KEYS.get(key,key),down=down,i=i,at=e['at'],event=e))
    return edges

def labels_for(rows, edges):
    times=[r['read_ended'] for r in rows]; onsets=[]; previous=None
    for i,row in enumerate(rows):
        own=row['slots'][0]; a=own.get('animation_internal_id'); phase=own.get('animation_elapsed_seconds')
        if not isinstance(phase,(int,float)): previous=None;continue
        if previous is None or a!=previous[0] or phase<previous[1]-.01: onsets.append((i,a))
        previous=(a,phase)
    tactics={}; proofs={}; rejected=[]; used=set()
    for e in edges:
        key=e['key']; family=FAMILIES.get(key)
        if key=='space' and e['down']:
            release=next((x for x in edges if x['key']==key and not x['down'] and e['at']<x['at']<=e['at']+.32),None)
            if release is None: continue
            family=ROLL; tactic=1
        elif e['down'] and family is not None: tactic=TACTICS[key]
        elif key=='guard':
            # Real physical Guard at its true source. Never backdate it into
            # the main model's earlier reset intent.
            tactic=10 if e['down'] else 11;family=None
        else: continue
        confirm=None
        if family:
            confirm=next(((j,a) for j,a in onsets if j not in used and a in family and e['at']<=times[j]<=e['at']+.55),None)
            if confirm and any(x['key']==key and x['down'] and e['at']<x['at']<times[confirm[0]] for x in edges): confirm=None
            if confirm is None:
                if key=='space':
                    rejected.append(dict(sequence=rows[e['i']]['sequence'],key=key,reason='ambiguous_Space_not_confirmed_Roll'));continue
                # A physically observed attack request remains a demonstration
                # even when it missed/was interrupted. The source mask must
                # still allow it; no future animation is required to invent it.
            else: used.add(confirm[0])
        i=e['i']
        if i in tactics: tactics[i]=-1;continue
        tactics[i]=tactic;proofs[i]=dict(event=e['event'],actual_animation=confirm[1] if confirm else None,
            confirmation_sequence=rows[confirm[0]]['sequence'] if confirm else None,
            label_confirmation_only_future_not_feature=True)
    return tactics,proofs,rejected


def consume_human_reset_opportunity(manager, mask):
    """Consume this attack's one intent decision without inventing an intent.

    The human has physical Guard/Light inputs, but no button for the policy's
    early commitment to future Guard+R1. Never begin the automated option on
    that evidence, and never offer the same attack's intent on a later frame.
    """
    option=manager.guard_reset_option
    if option is None or not option.deferred_intent or option.active is not None or not mask[22]:return None
    source=option.entry()
    if not source['allowed']:raise ValueError('offered reset intent has no matching attack source')
    option.considered_source=deepcopy(source)
    return source

def build(source, folder, destination, *, closed_rounds=None, actor_perspective=False, observe=None):
    if destination.exists(): raise FileExistsError(destination)
    destination.mkdir(parents=True)
    meta=read(source/'manifest.json');options=backend_options(meta,ROOT)
    b=FullPVPBackend(ROOT,destination/'offline','human336_replay',capture=False,**options)
    b.emit=lambda *a,**kw: None;b._poll_start_commit=lambda:None;b._remote_notice=lambda:None
    b.full_tactic_manager.verify_evidence()
    if b.fixed_normalization()!=meta['normalization']['config']: raise ValueError('exact source schema required')
    runtime=HumanRuntime();b.local=SimpleNamespace(runtime=runtime,row=None)
    raw=lines(folder/'samples.jsonl'); events=lines(folder/'human_inputs.jsonl')
    physical=[]; held=set()
    for event in events:
        edge=physical_edge(event)
        if edge is None:continue
        key,down=edge;key=KEYS.get(key,key)
        if down:held.add(key)
        else:held.discard(key)
        physical.append((event['at'],frozenset(held)))
    physical_times=[x[0] for x in physical]
    grouped=defaultdict(list)
    for row in raw:
        inp=row.get('input',{})
        if inp.get('control_owner')=='human' and inp.get('human_capture_phase')=='human_combat': grouped[inp['human_round']].append(row)
    validation_rounds=[1,2]
    if closed_rounds is not None:
        if not grouped or set(grouped)!=set(closed_rounds):
            raise ValueError('human rounds do not match the fully closed PPO batch')
        validation_rounds=[max(grouped)] if len(grouped)>=2 else []
    data=defaultdict(lambda:dict(obs=[],actions=[],masks=[],meta=[])); stats=[]; excluded=[];clock=[0.]
    with patch.object(FullPVPBackend,'start',forbid),patch.object(LocalGame,'start',forbid),patch.object(Partner,'start',forbid),patch('pvpbot2.full_pvp_env.time',SimpleNamespace(perf_counter=lambda:clock[0])):
        for number,rows in sorted(grouped.items()):
            split='validation' if number in validation_rounds else 'train'
            edges=edges_for(events,rows,number); tactics,proofs,rejected=labels_for(rows,edges)
            excluded.extend(dict(round=number,**x) for x in rejected)
            byrow=defaultdict(list)
            for e in edges: byrow[e['i']].append(e)
            b._clear_round_state();reset_replay(b,str(number));b.movement_feedback.reset()
            b.ledger.dead_latched=(False,False);b.ledger.first_death_at=None;b.policy_version=meta['manifest']['policy_version']
            count=Counter()
            for i,original in enumerate(rows[:-1]):
                row=deepcopy(original);now=row['read_ended'];clock[0]=now;following=rows[i+1]
                if actor_perspective and row.get('mode')=='opponent':
                    # 'opponent' denotes the peer worker's role. This loop is
                    # already restricted to physical human combat. The actor's
                    # facing and movement checks require its local combat mode.
                    row['mode']='combat'
                hi=bisect_right(physical_times,now)-1
                held=set(physical[hi][1]) if hi>=0 else set()
                row['input'].update(held=sorted(held),pending={},held_tactics={},control_owner='human_reconstructed',maintenance_held=[])
                runtime.row=row;b.local.row=row
                try:
                    b.current=b._frame(row);mask=b.action_masks()
                except Exception as ex:
                    count['frame_rejected']+=1
                    if count['frame_rejected']<5: excluded.append(dict(round=number,sequence=row['sequence'],reason=repr(ex)))
                    continue
                edge=byrow[i]; tactic=tactics.get(i,0)
                if observe is not None:
                    observe(row,mask,b)
                after=set(held)
                for e in edge:
                    if e['down']:after.add(e['key'])
                    else:after.discard(e['key'])
                direction=DIRECTION_FROM_HELD.get(frozenset(after&{'w','a','s','d'}))
                sprint=0
                if tactic!=1:
                    if any(e['key']=='space' and e['down'] for e in edge):sprint=1
                    elif any(e['key']=='space' and not e['down'] for e in edge):sprint=2
                uncertain_request=tactic==0 and any(e['down'] and e['key'] in TACTICS for e in edge)
                unknown_hold=tactic==0 and bool(held&{'light','heavy','skill'})
                unsupported=any(e['key'].startswith('vk_') or e['key'].startswith('mouse_') for e in edge)
                continuous=following['sequence']==row['sequence']+1 and 0<following['read_ended']-now<=.05 and not row.get('external_gap') and all(s.get('valid') and s.get('animation_clock_observed') for s in row['slots'])
                action=[direction,sprint,tactic]
                legal=direction is not None and tactic>=0 and all(mask[k] for k in [direction,9+sprint,12+tactic])
                if legal:
                    from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
                    proof=b.full_tactic_manager.sprint_proof
                    legal=not(tactic in (2,3,4) and (proof.get('attackblocked') or conditional_sprint_attack_blocked(proof,direction,sprint)))
                reset_source=consume_human_reset_opportunity(b.full_tactic_manager,mask)
                ambiguous_intent=reset_source is not None and tactic in (0,10)
                if reset_source is not None:count['consumed_reset_opportunity']+=1
                if continuous and legal and not (ambiguous_intent or uncertain_request or unknown_hold or unsupported):
                    d=data[split];d['obs'].append(b.current.observation.copy());d['actions'].append(action);d['masks'].append(mask.copy())
                    d['meta'].append(dict(round=number,sequence=row['sequence'],at=now,action=action,proof=proofs.get(i),
                        physical_held=sorted(held),source_observation_end=now,reconstructed=True))
                    count['accepted']+=1;count['tactic_'+str(tactic)]+=1
                else:
                    reason='human_early_reset_intent_unobservable' if ambiguous_intent else 'mask_or_joint_gate' if not legal else 'held_attack' if unknown_hold else 'unconfirmed_request' if uncertain_request else 'unmapped_key' if unsupported else 'discontinuous'
                    count[reason]+=1
                    if tactic>0 or ambiguous_intent:
                        record=dict(round=number,sequence=row['sequence'],action=action,reason=reason,mask=mask.tolist())
                        if reset_source is not None:record['reset_source']=reset_source
                        excluded.append(record)
                # Real human request history only; no policy probability, no IO.
                if ambiguous_intent and tactic==10:
                    # Keep the observed physical guard and movement history;
                    # manager.submit(tactic=10) would invent a macro commitment.
                    if legal:b.cadence.consume(action,now)
                    b.last_tactic='guard_hold';b.last_action_at=now
                elif legal and not unsupported and tactic>=0:
                    try: apply_recorded_request(b,dict(action=action,request_id=f'human336:{number}:{row["sequence"]}',at=now),row,mask,admitted=True)
                    except (ValueError,RuntimeError,AttributeError) as ex:
                        count['history_rejected']+=1
                        if count['history_rejected']<5:excluded.append(dict(round=number,sequence=row['sequence'],reason=repr(ex)))
                elif tactic>0:
                    from pvpbot2.full_tactics import TACTICS as NAMES
                    b.last_tactic=NAMES[tactic];b.last_action_at=now
            stats.append(dict(round=number,split=split,**count))
    # The production policy adds conditional facing/sprint support beyond
    # marginal masks. Check that exact support before any supervised update.
    import torch
    from pvpbot2.checkpoint import load_checkpoint
    from pvpbot2.boundary_ppo import BoundaryMaskablePPO
    torch.set_num_threads(1)
    model,_,_=load_checkpoint(source,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    for split,d in data.items():
        keep=[]
        with torch.no_grad():
            for lo in range(0,len(d['obs']),128):
                o=torch.as_tensor(np.asarray(d['obs'][lo:lo+128]));a=torch.as_tensor(np.asarray(d['actions'][lo:lo+128]));m=torch.as_tensor(np.asarray(d['masks'][lo:lo+128]))
                lp=model.policy.get_distribution(o,action_masks=m).log_prob(a)
                for j,value in enumerate(lp):
                    if torch.isfinite(value) and value>-1e5:keep.append(lo+j)
                    else:excluded.append(dict(split=split,**d['meta'][lo+j],reason='native_policy_conditional_support_rejected'))
        for key in d:d[key]=[d[key][i] for i in keep]
        native=Counter(x['round'] for x in d['meta'])
        for game in stats:
            if game['split']==split:
                game['accepted_after_native_policy_check']=native[game['round']]
    evidence={str(p):sha(p) for p in [folder/'samples.jsonl',folder/'human_inputs.jsonl',source/'manifest.json']}
    for split,d in data.items():
        out=destination/split;out.mkdir()
        np.savez_compressed(out/'dataset.npz',obs=np.asarray(d['obs'],np.float32),actions=np.asarray(d['actions'],np.int64),masks=np.asarray(d['masks'],bool))
        (out/'source_rows.json').write_text(json.dumps(d['meta']),encoding='utf8')
        manifest=dict(schema=b.schema,action_dimensions=meta['normalization']['config']['action_dimensions'],dataset_sha256=sha(out/'dataset.npz'),demonstration_not_ppo=True,trusted_labels=True,
            source_evidence=evidence,source_checkpoint=str(source),split_by_whole_game=True,validation_rounds=validation_rounds,
            physical_wait_and_movement_retained=True,unobserved_mental_intent_not_labeled=True,no_future_features=True,
            once_per_attack_guard_intent='consume_real_source_without_imputing_early_Guard_or_decline')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (destination/'audit.json').write_text(json.dumps(dict(stats=stats,excluded=excluded),indent=2),encoding='utf8')
    print(json.dumps(stats),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.source,a.folder,a.output)

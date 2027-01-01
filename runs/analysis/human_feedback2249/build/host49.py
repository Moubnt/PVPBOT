"""Offline reconstruction of V2248 behavior, including the actual jump mixture.

The historical jump adapter is required only to verify behavior probabilities.
Aerial requests remain in the reward timeline but are not student labels.
"""
from data49 import *
import data49
data49.PART=int(sys.argv[1])
from types import SimpleNamespace
from runs.analysis.human_feedback2231 import jump_policy as jp


def read_mixtures(log):
    traces={};turns=[]
    for line in (log/'events.jsonl').open('rb'):
        if b'"post_roll_' in line:
            e=src.json.loads(line)
            if e['event'].startswith('post_roll_'):
                turns.append(e)
        if b'v2231b_mixture' not in line:
            continue
        event=src.json.loads(line)
        if event['event']!='full_tactic_decision':
            continue
        rec=event['gates']['v2231b_mixture']
        assert rec['source'] not in traces and rec['base_jump_probability']==0
        mass={tuple(rec['action']):rec['mass']}
        assert rec['uses_current_observation'] and rec['action']==[0,0,12] and 0<rec['mass']<1
        traces[rec['source']]=mass
    return traces,turns


def run():
    version=2248
    src.psutil.Process().cpu_affinity([0 if data49.PART==1 else 6])
    torch.set_num_threads(1)
    log,eps=trial(version)
    dest=HERE/'replay'/tag(version)
    dest.mkdir(exist_ok=True,parents=True)
    spec=read(log/'profile_restart.json')
    traces,turns=read_mixtures(log)
    files=['configuration.json','episodes.jsonl','transitions.jsonl','events.jsonl','profile_restart.json',
           'learner/samples.jsonl','learner/input_events.jsonl','human_partner/collection.json',
           'human_partner/samples.jsonl','human_partner/human_inputs.jsonl']
    rep=src.s.replay
    rec=dict(data={f:sha(log/f) for f in files},source=spec['checkpoint_sha256'],signature=spec['signature'],
             adapter=spec['jump_weights_sha256'],games=[],code=sha(__file__),decoder=sha(rep.__file__))
    if data49.PART==1:
        stream_rows=rep.rows
        def completed(path):
            for x in stream_rows(path):
                if x.get('event')=='transition' and x['before']['episode_id']==eps[-1]['episode_id'][:-1]+'2':continue
                yield x
        with patch.object(rep,'rows',completed):
            groups=rep.host_actions(log,eps)
    else:groups=rep.host_actions(log,eps)
    if data49.PART==1:
        assert len(groups)==1
        stop=max(q['n'] for g in groups.values()for q in g)
        assert all(x["sample_id"].rsplit(":",1)[0] in (eps[0]["episode_id"],eps[0]["episode_id"][:-1]+"2") for x in turns)
        turns=[x for x in turns if x["sample_id"].rsplit(":",1)[0]==eps[0]["episode_id"]]
        traces={k:y for k,y in traces.items()if int(k.split(':')[-1])<=stop}
    clock=[0.]
    model,desc,_=src.get(version)
    pi=model.policy
    journal=rep.Journal(log/'events.jsonl')
    stream=iter(rows(log/'learner/samples.jsonl'))
    seen=set()
    def local_stream():
        for r in stream:
            u=r['slots'][0]
            if u.get('animation_internal_id') in batch.AIR or u.get('jump_lower_body_iframe_action_flag'):
                airborne.add(r['sequence'])
            yield r
    airborne=set()
    observations=local_stream()
    with (patch.object(rep.FullPVPBackend,'start',rep.forbid),
          patch.object(rep.LocalGame,'start',rep.forbid),
          patch.object(rep.Partner,'__init__',rep.forbid),
          patch.object(rep,'D',HERE),
          patch('pvpbot2.roll_turn_option.time',SimpleNamespace(perf_counter=lambda:clock[0])),
          patch('pvpbot2.full_pvp_env.time',SimpleNamespace(perf_counter=lambda:clock[0]))):
        backend=rep.make_backend(journal,'unbound',desc)
        src.sync_replay(model,desc,backend)
        # Restore the exact frozen turn branch and seed. No active controls.
        emitted=[]
        base_emit=backend.emit
        def emit(name,**d):
            if name.startswith('post_roll_'):emitted.append(dict(event=name,**d))
            base_emit(name,**d)
        backend.emit=emit
        guard,turn=parent.load_options(parent.FOLDER,read(log/'configuration.json')['run_id'])
        backend.roll_turn_option=turn
        # The raw Journal already replays physical guard inputs; no live guard adapter.
        adapter=backend.jump_policy_v2231b=jp.Adapter(backend,parent.checked()[1])
        native=backend.action_masks
        def verify():
            sampled=clock[0]
            # This technique evaluates WALK_DELAY during mask construction BEFORE inference.
            # Use the recorded pre-inference snapshot, not the post-inference timestamp.
            if turn.sequence.active:
                t=backend.local.row["input"]["snapshot_timing"]["completed_at"]
                assert backend.local.row["read_ended"]<=t<=sampled
                clock[0]=t
            try:m=native()
            finally:clock[0]=sampled
            if adapter.last is not None:
                sid,mask,mode,alpha=adapter.last
                mass={(0,0,mode):alpha}
                assert backend.current.sample_id==sid and np.array_equal(m,mask)
                assert mass.keys()==traces[sid].keys() and all(abs(p-traces[sid][a])<1e-8 for a,p in mass.items())
                seen.add(sid)
            return m
        backend.action_masks=verify
        for i,(eid,group) in enumerate(groups.items(),1):
            assert eid==eps[i-1]['episode_id']
            pre=[a for a in group if a['action_id'] in journal.exec]
            masses=[traces.get(a['from_sample_id'],{}) for a in pre]
            ptr=0
            def dist(x,action_masks):
                nonlocal ptr
                m=action_masks.copy()
                pending=masses[ptr:ptr+len(x)]
                ptr+=len(x)
                assert np.array_equal(m[:,24],[any(k[2]==12 for k in p) for p in pending])
                m[:,24]=False
                law=pi.get_distribution(x,action_masks=m)
                def lp(act):
                    result=law.log_prob(act)+torch.tensor([np.log1p(-sum(p.values())) for p in pending],dtype=x.dtype)
                    for j,(a,p) in enumerate(zip(act.tolist(),pending,strict=True)):
                        extra=p.get(tuple(a))
                        if extra:
                            logp=torch.tensor(np.log(extra),dtype=x.dtype)
                            result[j]=logp if a[2]==12 else torch.logaddexp(result[j],logp)
                    return result
                return SimpleNamespace(log_prob=lp)
            data,audit=rep.episode(backend,clock,journal,SimpleNamespace(get_distribution=dist,
                    predict_values=pi.predict_values),observations,group,'host')
            assert ptr==len(pre) and audit['verified']>0
            mass_by_seq={a['n']:p for a,p in zip(pre,masses,strict=True)}
            data['mass']=np.array([sum(mass_by_seq[n].values()) for n in data['seq']],float)
            data['approx']=np.zeros(len(data['seq']),bool)
            data['aerial']=np.array([n in airborne or a[2]==12 or any(k[2]!=12 for k in mass_by_seq[n])
                                     for n,a in zip(data['seq'],data['a'],strict=True)])
            f=dest/f'g{i}.npz'
            np.savez_compressed(f,**data)
            audit['digest']=sha(f)
            write(dest/f'g{i}.json',audit)
            rec['games'].append(dict(local=i,episode=eid,digest=sha(f),audit=sha(dest/f'g{i}.json'),
                            counts=audit['counts'],verified=audit['verified'],total=len(group)))
            print(i,len(group),audit['verified'],audit['counts'],int(data['aerial'].sum()),flush=True)
    assert seen==set(traces)
    write(dest/'turn_replay.json',dict(archive=turns,replay=emitted))
    assert len(emitted)==len(turns)
    for x,y in zip(emitted,turns,strict=True):
        for k in ['sample_id','event','direction','stage','action','draw','original_mask','demonstrated_choice','light_allowed']:
            assert x.get(k)==y.get(k),(x,y)
    rec['turn_replay']=sha(dest/'turn_replay.json')
    rec.update(verified_branch=sorted(seen),airborne=sorted(airborne))
    write(dest/'index.json',rec)


if __name__=='__main__':
    run()

"""Verified physical actions, actor inputs, and separate per-frame, pre-ban jump eligibility."""
from source32 import *
sys.path.insert(0,str(ROOT/'scripts'))
import build_human_clone_dataset as tool
from collections import defaultdict
from pvpbot2.full_tactics import TACTICS
def origin(v):return (*trial(v),tag(v))
def build(v):
    run,eps,name=origin(v)
    folder=run/'human_partner';last=len(eps)
    report=read(folder/'human_capture_result.json')
    assert report['human_side']=='partner' and not report['journal_error'] and not report['automated_combat_requests_allowed']
    dest=T/'physical'/name
    if dest.exists():assert not (dest/'receipt.json').is_file() and not (dest/'audit.json').is_file();dest.rename(dest.with_name(dest.name+'_incomplete_'+str(__import__('time').time_ns())))
    ck=bind.actor(BASE)[0];valid=list(range(1,last+1))
    seen=defaultdict(list);observed=defaultdict(list);original_masks=defaultdict(list);details=defaultdict(list)
    gates_info={};bad=[];original=tool.apply_recorded_request;lines=tool.lines
    def source(path):return lines(path)
    def wrap(backend,request,row,mask,**kwargs):
        try:return original(backend,request,row,mask,**kwargs)
        except Exception as exc:
            bad.append([row['sequence'],str(exc)])
            raise
    def observe(row,mask,b):
        i=row['input']['human_round']
        assert row['input']['human_input_events_are_authoritative'] and i in valid
        t=b.full_tactic_manager
        seen[i].append(row['sequence'])
        observed[i].append(b.current.observation.copy())
        original_masks[i].append(mask.copy())
        gates=t.gates['actions']
        details[i].append([row['sequence'],sorted(row['input']['held']),*[gates[TACTICS[k]].get('reason') for k in (12,3)],t.tracker.pending_tactic,b.tactic_confirmation.pending_tactic])
        q=t.guard_reset_option
        entry=q.entry() if q is not None else {}
        gates_info[row['sequence']]=dict(enabled=row['input'].get('enabled'),reset=entry, 
            sprint=t.sprint_proof.get('attackblocked'),sprint_state=t.sprint_proof.get('mode'),gate=t.gates['actions'][TACTICS[10]].get('reason'),
            plain=t.gates['actions'][TACTICS[2]].get('reason'),can_stop=bool(mask[14] and mask[0] and mask[9]),
            rt=t.gates['actions'][TACTICS[1]].get('reason'),jump=t.gates['actions'][TACTICS[12]].get('status'))
        mask[24]=False
    with patch.object(tool,'lines',source),patch.object(tool,'apply_recorded_request',wrap),patch.dict(tool.KEYS,{'vk_37':'heavy','vk_39':'skill'}),patch.dict(tool.FAMILIES,
         {'light':tool.LIGHT|{27033030,27033040,27033050},'heavy':tool.HEAVY|{27033240},
          'jump':tool.FAMILIES['jump']|{10202011,10202020,10202021}}):
        tool.build(ck,folder,dest,closed_rounds=valid,actor_perspective=True,observe=observe)
    assert len(bad)==sum(x.get('history_rejected',0) for x in read(dest/'audit.json')['stats'])
    write(dest/'gates_info.json',gates_info)
    write(dest/'bad.json',bad);write(dest/'detail.json',details)
    m,_,_=get()
    with torch.no_grad():
        for i in valid:
            x=torch.from_numpy(np.stack(observed[i]))
            values=torch.cat([m.policy.predict_values(b).reshape(-1) for b in x.split(128)])
            assert torch.isfinite(values).all()
            np.savez(dest/f'value{i}.npz',seq=seen[i],value=values.cpu().numpy())
            np.savez_compressed(dest/f'raw{i}.npz',seq=seen[i],x=x.numpy(),m=np.stack(original_masks[i]))
    fs={str(f.relative_to(ROOT)):sha(f)for f in [folder/'samples.jsonl',folder/'human_inputs.jsonl',ck/'manifest.json',
       Path(tool.__file__),Path(__file__),*sorted(dest.rglob('*.*'))] if f.is_file()}
    write(dest/'receipt.json',dict(files=fs,actor=BASE,group=name))
if __name__=='__main__':
    torch.set_num_threads(1)
    for v in map(int,sys.argv[1:]):
        pin(6)
        build(v)

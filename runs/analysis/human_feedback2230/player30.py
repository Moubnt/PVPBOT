"""Human player viewpoint, only local observations, with physical action evidence."""
from source30 import *
sys.path.insert(0,str(ROOT/'scripts'))
import build_human_clone_dataset as tool
from collections import defaultdict

def build(v):
    run,eps=trial(v)
    folder=run/'human_partner'
    report=read(folder/'human_capture_result.json')
    assert report['human_side']=='partner' and not report['journal_error'] and not report['automated_combat_requests_allowed']
    dest=T/'physical'/tag(v)
    assert not dest.exists()
    ck=bind.actor(2229)[0]
    seen=defaultdict(list)
    observed=defaultdict(list)
    def observe(row,mask,b):
        # An actual jump is never relabelled as waiting. Exclude only that unavailable action.
        mask[24]=False
        i=row['input']['human_round']
        assert row['input']['human_input_events_are_authoritative'] and i in range(1,7)
        seen[i].append(row['sequence'])
        observed[i].append(b.current.observation.copy())
    with patch.dict(tool.KEYS,{'vk_37':'heavy','vk_39':'skill'}),patch.dict(tool.FAMILIES,
         {'light':tool.LIGHT|{27033030,27033040,27033050},'heavy':tool.HEAVY|{27033240},
          'jump':tool.FAMILIES['jump']|{10202011,10202020,10202021}}):
        tool.build(ck,folder,dest,closed_rounds=list(range(1,7)),actor_perspective=True,observe=observe)
    m,_,_=get()
    with torch.no_grad():
        for i in range(1,7):
            x=torch.from_numpy(np.stack(observed[i]))
            values=torch.cat([m.policy.predict_values(b).reshape(-1) for b in x.split(128)])
            assert torch.isfinite(values).all()
            np.savez(dest/f'value{i}.npz',seq=seen[i],value=values.cpu().numpy())
    fs={str(f.relative_to(ROOT)):sha(f)for f in [folder/'samples.jsonl',folder/'human_inputs.jsonl',ck/'manifest.json',
       Path(tool.__file__),Path(__file__),*sorted(dest.rglob('*.*'))] if f.is_file()}
    write(dest/'receipt.json',dict(files=fs,actor=2229,group=tag(v)))
if __name__=='__main__':
    torch.set_num_threads(1)
    for v in map(int,sys.argv[1:]):build(v)

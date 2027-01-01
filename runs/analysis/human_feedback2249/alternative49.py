"""Sensitivity check: hold the chosen local readouts fixed, exchange only
the candidate's residual backbone for one with better human alignment."""
from robust49 import *
def run():
    actor,meta,ds,_,spec=init()
    net=actor.policy
    seed=deepcopy(net.state_dict())
    chosen=read(T/'selection.json')
    rows=[];diag={};paths={}
    for block in (0,1):
        held={1,3,5,8,10,11} if block==0 else {2,4,6,7,9,12}
        test=[d for d in ds if d['version']>=2237 and d['game']in held]
        train=[d for d in ds if not (d['version']>=2237 and d['game']in held)]
        data=read(T/f'joint_{block}.json')
        diag[str(block)]={'parent':data['diagnostic']['parent']}
        for mode in ('diverse','interval'):
            path=T/'development'/f'{block}_{mode}_3.pt';paths[path.name]=sha(path)
            net.load_state_dict({**seed,**torch.load(path,map_location='cpu',weights_only=True)},strict=True)
            for key,h in [('local',net.spacing_light_readout.net),('roll',net.defense_roll_readout.net)]:
                code=chosen['calibration'] if key=='local' else chosen['roll']
                p=T/'development'/f'{key}_{block}_{code}.pt'
                assert sha(p)==data['states'][p.name]
                h.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['head'])
            scores=validate(net,train,test)
            diag[str(block)][mode]=validate_opportunities(net,test)
            rows.extend(dict(fold=block,mode=mode,**q)for q in scores)
            print(block,mode,flush=True)
    stats={}
    for mode in ('diverse','interval'):
        for role in ('host','human'):
            sub=[r for r in rows if r['role']==role and r['mode']==mode]
            vals=lambda cond:float(np.mean([500*(r['near']+r['A']) for r in sub if cond(r)]))
            stats[mode+'_'+role]=dict(n=len(sub),mean=vals(lambda r:True),new=vals(lambda r:r['version']==2248),
              recent=vals(lambda r:r['version']>=2246),first=vals(lambda r:r['game']<=6),last=vals(lambda r:r['game']>6))
            print(mode,role,stats[mode+'_'+role])
    write(T/'review/alternative.json',dict(selection=sha(T/'selection.json'),source=sha(__file__),files=paths,rows=rows,diag=diag,stats=stats))
if __name__=='__main__':run()

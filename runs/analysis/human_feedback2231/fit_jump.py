"""Fit a separate jump / airborne Heavy policy on local, closed, physical trajectories."""
from contexts import *
sys.path.insert(0,str(ROOT))
from runs.analysis.human_feedback2231.jump_policy import kernel, probability,supported
import torch,hashlib,itertools
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
torch.set_num_threads(1)
def stationary(row):
    return row[5] and set(row[8])<={'space'}
def build():
    frames=read(D/'contexts.json')
    cases=read(D/'cases.json')
    video=read(D/'video_frames.json')
    assert len(video)==len(cases) and len(set((r[0],r[1])for r in frames if r[2]=='human'))==24
    idx={(r[0],r[3]):r for r in frames if r[2]=='human'}
    stamps={(r['group'],r['key']):r for r in video}
    yy={'jump':set(),'heavy':set()};wl=defaultdict(list);labels=[]
    later=set()
    for c in cases:
        name=c['group'];f=c['key'];ident=(name,f)
        assert stamps[ident]['game']==c['local'] and stamps[ident]['ok']==c['ok']
        jump=idx[ident]
        # No repeated teaching for the same jump, including a held/re-tapped F.
        later.update((name,k)for k in range(f+1,f+c['slam']))
        if not c['ok']:continue
        assert c['attack']==27033230 and c['rolling_attack']>0 and 0<c['jump']<=4
        assert idx[(name,f+c['jump'])][4][0]==10202000
        assert c['dealt'][0][0]>c['slam'] and not c['took'] and c['heavy']
        assert not any(k in jump[8]for k in ('w','a','s','d')) and jump[9]=='cancel_kind_unavailable'
        a,t,b,u,d=jump[4]
        # The pre-input proof applies to a single effective layer only.
        # A simultaneously playing upper guard has its own cancel clock.
        folder=ROOT/'runs/live'/('human_restart_'+name.split('_')[1]+'_'+name)/'human_partner'
        own=next(x['slots'][0] for x in rows(folder/'samples.jsonl')if x['sequence']==f)
        companion=(own.get('animation_clock_companion') or {}).get('animation_id')
        why=None
        if not stationary(jump):why='held or unavailable'
        elif companion is not None and companion!=a:why='different upper layer'
        else:
            yy['jump'].add(ident)
            wl[str(a)].append(t)
        start=f+c['heavy'][0]
        # Project a physically buffered Heavy only onto the same decision or
        # one adjacent legal time step while still in Jump. Never label a
        # running R2, a blocked direction or a frame already showing the result.
        use=next((k for k in (start,start+1)if k<f+c['slam']and (name,k)in idx and
                     idx[(name,k)][4][0]==10202000 and idx[(name,k)][7]and idx[(name,k)][11]),None)
        if use is not None: yy['heavy'].add((name,use))
        labels.append(dict(group=name,episode=c['episode'],local=c['local'],key=f,
           jump_used=ident in yy['jump'],excluded_jump_reason=why,held=jump[8],jump_anim=f+c['jump'],heavy_press=start,heavy_used=use,
           slam=f+c['slam'],outgoing=c['dealt'],incoming=c['took'],enemy_roll_attack=f+c['rolling_attack']))
    windows={k:[min(v),max(v)]for k,v in wl.items()}
    items={'jump':[],'heavy':[]}
    for ident,row in idx.items():
        if stationary(row)and supported(windows,row[4])and ident not in later:
            items['jump'].append((row,float(ident in yy['jump'])))
        if row[4][0]==10202000 and row[7]and row[11]and not ('heavy'in row[8]and ident not in yy['heavy']):
            if not any(ident[0]==g and 0<ident[1]-k<=10 for g,k in yy['heavy']):
                items['heavy'].append((row,float(ident in yy['heavy'])))
    for k in items:assert sum(y for _,y in items[k])==len(yy[k])>1
    return frames,cases,labels,items,windows
def fit(stage,items,penalty):
    centres=[row[4]for row,y in items if y]
    design=torch.tensor([[kernel(row[4],c,stage)for c in centres]for row,y in items],dtype=torch.float64)
    target=torch.tensor([y for row,y in items],dtype=torch.float64)
    coef=torch.zeros(len(centres),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([coef],lr=.035)
    def predict():return -torch.expm1(-design.mv(coef))
    assert torch.count_nonzero(predict())==0
    losses=[]
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        objective=(predict()-target).square().sum()+penalty*coef.square().sum()
        if i in (0,49,99,199):losses.append(float(objective.detach()))
        objective.backward()
        opt.step()
        with torch.no_grad():coef.clamp_(min=0.)
    assert losses[-1]<losses[0] and torch.isfinite(coef).all()
    return dict(stage=stage,centres=centres,coef=coef.detach().tolist(),losses=losses,zero_init=True,
             examples=len(items),positive=len(centres),loss='regularized Brier',penalty=penalty)
def review(h,frames,stage,windows):
    rows=[];risks=defaultdict(list)
    for r in frames:
        if stage=='jump':
            if not stationary(r)or not supported(windows,r[4]):continue
        else:
            if r[4][0]!=10202000 or not r[7]or not r[11]:continue
        p=probability(h,r[4])
        if p>0:
            if stage=='jump':assert r[4][2]in (27110,27111,27112,27113)
            rows.append([r[0],r[1],r[2],r[3],p,r[4]])
            risks[r[2]].append(p)
    return dict(rows=rows,summary={who:dict(n=len(v),peak=max(v),mass=sum(v))for who,v in risks.items()})
def run():
    assert (H/'v2231/ready.json').exists()
    frames,cases,labels,items,windows=build()
    obj=dict(branch='V2231b',weights_version=2231,parent=read(H/'v2231/ready.json')['sha'],windows=windows,
        format='two_stage_nonnegative_kernel_v1',causal=['local animation','own phase','opposing animation','other phase','planar distance'])
    audit=dict(examples=labels,matched=len(labels),all_jump_heavy=len(cases),groups=24,heldout={},replay={})
    for stage,penalty in [('jump',1.2),('heavy',.16)]:
        # Folds hold out complete bouts, including every other example in the same bout.
        obj[stage]=fit(stage,items[stage],penalty)
        audit['replay'][stage]=review(obj[stage],frames,stage,windows)
        loo=[]
        for g,i in sorted(set((r[0],r[1])for r,y in items[stage]if y)):
            training=[(r,y)for r,y in items[stage]if (r[0],r[1])!=(g,i)]
            left=fit(stage,training,penalty)
            for r,y in items[stage]:
                if (r[0],r[1])==(g,i)and y:loo.append([g,i,r[3],probability(left,r[4])])
        audit['heldout'][stage]=loo
        print(stage, obj[stage]['examples'],obj[stage]['positive'],audit['replay'][stage]['summary'],[round(x[-1],3)for x in loo])
    audit['cross_validation_scope']='weights only, common calibrated action vocabulary. No win-rate inference.'
    save(D/'fit_review.json',audit)
    save(D/'weights.json',obj)
if __name__=='__main__':run()

"""V2255 offline policy refinement. Credit assignment has no live inputs or intervention."""
from inputs55 import *
from unittest.mock import patch
from check31 import joint

# Same updates on both starts. The signed V2254 runtime, calibration and controls 
# are identical. Only the three learned heads vary between V2253 and V2254.
METHODS={'full53':(.55,.045,1.23),'full54':(.55,.045,1.23),
         'elastic53':(.55,.045,1.23),'elastic54':(.55,.045,1.23)}
EXCHANGE={k:(.34 if k.startswith('elastic') else 0.) for k in METHODS}
STARTS={k:2253 if k.endswith('53') else 2254 for k in METHODS}
HUMAN_LATEST=.035

def anchor_parameters(net):
    base=deepcopy(net.state_dict())
    other=reg.prev
    files={2254:Y,2253:other.T}
    anchors={}
    for v,folder in files.items():
        state=folder/'trial01/state.pt'
        assert sha(state)==read(folder/'trial01/fit.json')['state']
        anchors[v]=torch.load(state,map_location='cpu',weights_only=True)['policy']
        assert set(anchors[v])==set(base)
    assert all(torch.equal(v,anchors[2254][k]) for k,v in base.items())
    delta={k for k,v in base.items() if not torch.equal(v,anchors[2253][k])}
    assert delta==set(reg.CORE_PARAMETERS)
    assert all(sha(other.FOLDER/key)==sha(reg.FOLDER/key) for key in
         ['guard.json','turn.json','jump.json','checkpoint/calibration48.json'])
    return anchors

def anchor_refs(net,ds,anchors):
    # Reconstruct both behavior references before training. Evaluation scores
    # always compare with the SAME frozen V2254 probabilities, independent of seed.
    verify=read(Y/'reference.json')
    assert verify['parent']==reg.prev.EXPECTED and verify['dataset']==sha(Y/'batch.json')
    old={(r['group'],r['game'],r['role']):r for r in verify['rows']}
    fresh=[d for d in ds if d['fresh']]
    assert len(old)==len(ds)-len(fresh)
    net.load_state_dict(anchors[2253])
    for d in ds:
        d['reference54']={k:d[k] for k in ('ref','ct','cm') if k in d}
        if not d['fresh']:
            logged=old[key(d)]
            assert logged['observations']==len(d['a'])
            d['reference53']={k:np.array(logged[k])for k in d['reference54']}
        else:
            d['ref']=evaluate(net,d)
    cr.setup(net,fresh)
    for d in fresh:
        d['reference53']={k:d[k] for k in d['reference54']}
    reset(net,ds,anchors,2254)

def reset(net,ds,anchors,start):
    net.load_state_dict(anchors[start],strict=True)
    net.eval()
    for d in ds:d.update(d['reference'+str(start)[-2:]])

def geometry(net,ds):
    from pvpbot2.defense_roll_readout import FEATURE_SPECS
    fields=dict(zip((n for n,_ in FEATURE_SPECS),net.spacing_light_readout.indices.cpu().numpy()))
    for d in ds:
        if d['side']!='host':continue
        def field(k):return d['x'][:,fields[k]]
        d['dist']=np.where(field('position_valid')>.5,field('distance_over_20')*20,-1.)
        d['vel']=np.where(field('velocity_valid')>.5,field('relative_forward_speed_over_15')*15,0.)
        d['visible_window']=field('enemy_frame_attack0_present')>.5
        assert np.isfinite(d['dist']).all() and np.isfinite(d['vel']).all()
def comparison(group):
    # One contribution per duel and observed context. Opening size and closing
    # speed are used for a baseline only. The policy still sees all legal moves.
    bins=defaultdict(list);freq=Counter()
    for d in group:
        j=d['j'];act=d['a'][:,2];masks=np.packbits(d['m'][:,12:],axis=1)
        # Use health from BOTH sides for all decisions. Include the trade even
        # when a reset is requested between the first and the returning hit.
        q=.35*d['fast']+.65*d['local']
        d['pair_adv']=q.copy()
        d['rarity']=np.ones(len(j))
        d['alt']=np.zeros(len(j))
        ix=np.flatnonzero(d['free_tactic'])
        dist=np.floor(d['dist']/2.).astype(int).clip(-1,5)
        speed=np.rint(d['vel']/4.).astype(int).clip(-2,2)
        cases=defaultdict(list)
        for k in ix:
            own,other=map(int,d['tokens'][k])
            own=46 if 46<=own<=49 else 456 if 456<=own<=459 else own
            key=(own,other,masks[k].tobytes(),int(dist[k]),int(speed[k]))
            cases[key].append(k)
        freq.update(set(c[1:3] for c in cases))
        for key,ids in cases.items():
            bins[key].append((d,ids,float(np.mean(q[ids]))))
    for key,cases in bins.items():
        total=sum(avg for _,_,avg in cases)
        # Smooth the leave-one-duel-out estimate. Limit the leverage of
        # unusual encounters and do not name or label any individual attack.
        rarity=np.clip((len(group)/(freq[key[1:3]]+1.))**.30,1.,2.35)
        for d,ids,avg in cases:
            d['pair_adv'][ids]-=(total-avg)/(len(cases)+3.)
            d['rarity'][ids]=rarity
    # Compare the first choice in each distinct opportunity to the other
    # options actually used in *other* games. No attack IDs or target labels.
    pop=defaultdict(list)
    for d in group:
        masks=np.packbits(d['m'][:,12:],axis=1)
        j=d['j'];a=d['a'][:,2]
        cut=np.r_[True,(np.diff(j)>1)|(a[:-1]!=0)|(np.diff(d['tokens'],axis=0)!=0).any(1)|(np.diff(masks,axis=0)!=0).any(1)]
        cells=defaultdict(list)
        # An active choice later in the same window must not be counted
        # again as an initial decision to wait.
        runs=np.flatnonzero(cut)
        for x,y in zip(runs,np.r_[runs[1:],len(j)]):
            if not d['free_tactic'][x]:continue
            k=y-1 if a[y-1] else x
            key=(int(d['tokens'][k,1]),masks[k].tobytes(),int(d['dist'][k]//2.5))
            cells[key,int(a[k])].append(k)
        for (key,action),ids in cells.items():
            utility=.45*d['fast'][ids]+.55*d['local'][ids]
            pop[key].append((d,action,ids,utility))
    for cases in pop.values():
        by=defaultdict(list)
        for d,a,idx,u in cases:by[a].append((id(d),float(u.mean())))
        if len(by)<2:continue
        for d,a,idx,u in cases:
            other=[v for act,arr in by.items() if act!=a for who,v in arr if who!=id(d)]
            if len(other)<2:continue
            margin=(u-np.mean(other))*len(other)/(len(other)+4.)
            priority=np.where(d['visible_window'][idx],1.4,1.)
            d['alt'][idx]=np.clip(margin,-.22,.22)*priority*d['rarity'][idx]
def rate(method):return old.RATE*3*METHODS[method][2]

def host_credit(group):
    # Group comparable choices by the visible pair of animation tokens and legal moves.
    comparison(group)
    cr.relative_credit(group)
    buckets=defaultdict(list)
    for d in group:
        cr.until_next_commit(d)
        j=d['j'];r=d['r'];t=d['a'][:,2]
        active=j[t!=0]
        # Short-horizon effect until the next tactical request. A decision
        # to wait includes the near future, avoiding zero credit per idle tick.
        cs=np.r_[0.,np.cumsum(r,dtype=float)]
        stop=np.minimum(j+30,np.r_[active,len(r)][np.searchsorted(active,j,side='right')])
        seen=cs[stop]-cs[j]
        d['effect']=np.where(t!=0,.72*seen+.28*d['local'],.45*d['fast']+.55*d['local'])
        d['contrast']=d['effect'].copy()
        masks=np.packbits(d['m'][:,12:],axis=1)
        cluster=defaultdict(list)
        for k in np.flatnonzero(d['free_tactic']):
            own,enemy=d['tokens'][k]
            own=46 if 46<=own<=49 else 456 if 456<=own<=459 else own
            cluster[own,enemy,masks[k].tobytes()].append(k)
        # One vote per duel, shrink relative baseline when context is sparse.
        for k,indices in cluster.items():
            buckets[k].append((d,indices,float(d['effect'][indices].mean())))
        # Adjacent frames of exactly the same legal option are one exposure.
        cuts=(np.diff(j)>1)|(np.diff(d['tokens'],axis=0)!=0).any(1)|(np.diff(masks,axis=0)!=0).any(1)|(t[:-1]!=0)
        ids=np.cumsum(np.r_[0,cuts])
        d['exposure']=1./np.sqrt(np.bincount(ids)[ids])
    for games in buckets.values():
        total=sum(v for _,_,v in games)
        for d,ids,v in games:
            d['contrast'][ids]-=(total-v)/(len(games)+2.)
    for d in group:
        d['importance']=np.exp(d['ref']-d['logged_lp']).clip(.8,1.2)
    stats={k:standardize(group,k) for k in ['A','local','segment','relative','contrast','pair_adv']}
    for d in group:
        def term(k,extra=False,movement=False):
            z=d[k];mean,sd=stats[k]
            v=((z-.70*z.mean()-.30*mean)/sd).clip(-3.,3.)*d['group_w']*d['importance']
            if not movement:v*=d['free_tactic']
            if extra:v*=d['exposure']
            return v/max(abs(v).sum(),1.e-8)
        d['paired']=.22*term('A',True)+.78*term('pair_adv',True)
        d['usual']=.1*term('A')+.125*term('local')+.275*term('relative')+.50*term('segment')
        d['separate']=.16*term('A',True)+.18*term('local',True)+.66*term('contrast',True)
        d['move_raw']=.45*term('A',movement=True)+.55*term('local')
def human_credit(group):
    # Full original POV return. Contrast within the same movement action.
    join=lambda k:np.concatenate([d[k]for d in group])
    a,w=join('a'),join('group_w')
    def standard(k):
        q=join(k);return ((q-q.mean())/max(q.std(),.03)).clip(-2,2)
    v=.55*standard('local')+.45*standard('A')
    active=a[:,2]!=0
    for dr,sp in set(map(tuple,a[~active,:2])):
        ix=(~active)&(a[:,0]==dr)&(a[:,1]==sp)
        v[ix]-=np.average(v[ix],weights=w[ix])
    v[active]=np.expm1(np.clip(v[active],-.7,.7))
    idx=0
    for d in group:
        stop=idx+len(d['a'])
        d['screened']=(v*w)[idx:stop]
        idx=stop
def prepare(ds):
    host_credit([d for d in ds if d['side']=='host'])
    for recent in [False,True]:
        part=[d for d in ds if d['side']=='human' and d['fresh']==recent]
        if part:human_credit(part)
def weight(ds,recipe):
    k,h,_=METHODS[recipe]
    groups=defaultdict(list);hm=defaultdict(list)
    for d in ds:
        if d['side']=='host':
            d['wt']=(1.-k)*d['usual']+k*d['separate']
            blend=EXCHANGE[recipe]
            if blend:
                bonus=d['paired'].copy()
                if recipe.startswith('elastic'):bonus*=d['rarity']
                bonus*=abs(d['wt']).sum()/max(1.e-8,abs(bonus).sum())
                d['wt']=(1.-blend)*d['wt']+blend*bonus
                if recipe.startswith('elastic'):
                    aux=d['importance']*d['alt']
                    if abs(aux).sum()>1.e-6:
                        d['wt']=.78*d['wt']+.22*abs(d['wt']).sum()*aux/abs(aux).sum()
            d['wm']=d['move_raw'].copy()
            groups[d['block']].append(d)
        else:
            d['weight']=d['screened'].copy()
            hm[d['fresh']].append(d)
    def rescale(group,field,mass):
        n=sum(abs(d[field]).sum()for d in group)
        assert n>0
        for d in group:d[field]*=mass/n
    for group in groups.values():
        share=len(group)/sum(map(len,groups.values()))
        rescale(group,'wt',.88*(1.-h)*share)
        rescale(group,'wm',.12*(1.-h)*share)
        for d in group:d['weight']=d['wt']+d['wm']
    for recent,group in hm.items():
        rescale(group,'weight',h*(1. if len(hm)==1 else HUMAN_LATEST if recent else 1.-HUMAN_LATEST))
def stream55(ds,recipe):
    # Keep the exact role and minibatch order of credit49.pack. Copy only the
    # retained rows, directly into a temporary file mapping (Windows commit limit).
    import tempfile
    out=[]
    for role in ROLES:
        keep=[d for d in ds if d['side']==role]
        keys=['a','m','parent_mass','ref','weight']
        if role=='host':keys+=['ct','cm','wt','wm']
        index=[np.flatnonzero((d['wt']!=0)|(d['wm']!=0)) if role=='host' else np.arange(len(d['a'])) for d in keep]
        pack={k:np.concatenate([d[k][i] for d,i in zip(keep,index)])for k in keys}
        shape=(sum(map(len,index)),*keep[0]['x'].shape[1:])
        with tempfile.TemporaryFile(dir=T) as f:
            x=np.memmap(f,dtype=keep[0]['x'].dtype,mode='w+',shape=shape)
            start=0
            for d,i in zip(keep,index):
                x[start:start+len(i)]=d['x'][i]; start+=len(i)
            assert start==len(x)==len(pack['a'])
            out.append(dict(side=role,x=x,**pack))
    return out

def train(net,ds,name,steps):
    cr.RECIPES[name]=(.12,.30,METHODS[name][1],.90,'residual')
    # Reuse the same off-policy optimizer as V2251, explicitly varying only credit and trust scale.
    with patch.object(cr,"pack",stream55),patch.object(cr,'weight_split',weight),patch.object(cr,'RATE',rate(name)/3/(1.4 if name=='cover' else 1.)):
        result=cr.split_update(net,ds,name,steps)
    assert abs(result[1].param_groups[0]['lr']-rate(name))<1.e-15
    return result

def metrics(net,learn,hold):
    scales={(s,k):standardize([d for d in learn if d['side']==s],k) for s in ROLES for k in ['near','A']}
    rows=[]
    for d in hold:
        ix=d['free_tactic'] if d['side']=='host' else np.ones(len(d['a']),bool)
        change=evaluate(net,d)-d['reference54']['ref']
        relative=np.expm1(change).clip(-.2,.2)
        r=dict(group=d['group'],role=d['side'],game=d['idx'],version=d['version'],block=d['block'],n=int(ix.sum()),
            drift=float(abs(change).mean()),maximum=float(abs(change).max()))
        for k in ['near','A']:
            mu,sd=scales[d['side'],k]
            z=((d[k]-mu)/sd).clip(-3.,3.)
            r[k]=float((z[ix]*relative[ix]).mean()*1000)
        r['score']=.5*(r['near']+r['A'])
        rows.append(r)
    return rows


def fold_for(d):
    if d['version']==2254:return int(d['idx'] in (2,4,6))
    if d['version']==2253:return int(d['idx'] in (2,4,6,7,9,11))
    return (d['version']-2237)%2

def crossval():
    deadline=time.monotonic()+1800
    while not (T/'reference.json').exists():
        assert time.monotonic()<deadline
        if 'Traceback' in (T/'inputs.err').read_text(encoding='utf8',errors='ignore'):raise ValueError('inputs')
        time.sleep(2)
    time.sleep(2)
    obj,meta,ds,_,spec=init()
    net=obj.policy
    geometry(net,ds)
    anchors=anchor_parameters(net)
    anchor_refs(net,ds,anchors)
    print('verified',len(ds),'paired records',flush=True)
    for fold in (0,1):
        hold=[d for d in ds if fold_for(d)==fold]
        learn=[d for d in ds if fold_for(d)!=fold]
        assert not {key(d)[:2] for d in hold} & {key(d)[:2] for d in learn}
        assert sum(d['side']=='host'and d['version']>=2253 for d in hold)==9
        assert sum(d['side']=='host'and d['fresh'] for d in hold)==3
        report=[]
        print('fold',fold,len(learn),len(hold),flush=True)
        last=None
        for name in ('full53','elastic53','full54','elastic54'):
            path=T/f'cv{fold}_{name}.pt'
            log=path.with_suffix('.json')
            tag=dict(code=sha(__file__),base_code=sha(T/'base55.py'),dataset=sha(T/'batch.json'),
                     reference=sha(T/'reference.json'),parent=reg.EXPECTED,start=STARTS[name],
                     start_source=reg.prev.EXPECTED if STARTS[name]==2253 else reg.EXPECTED,
                     old_reference=sha(Y/'reference.json'))
            if log.exists():
                o=read(log)
                assert o['tag']==tag and o['weights']==sha(path)
                report.extend(o['rows'])
                continue
            reset(net,ds,anchors,STARTS[name])
            if STARTS[name]!=last:
                prepare(learn)
                last=STARTS[name]
            trained,opt,history=train(net,learn,name,3)
            rows=[dict(r,mode=name,fold=fold,groupid=key(d)[1])for r,d in zip(metrics(net,learn,hold),hold,strict=True)]
            report.extend(rows)
            torch.save({k:v.detach() for k,v in trained.items()},path)
            write(log,dict(tag=tag,weights=sha(path),history=history,rows=rows))
            print(fold,name, np.mean([r['score']for r in rows if r['role']=='host']),flush=True)
        write(T/f'cv{fold}.json',dict(fold=fold,code=sha(__file__),base_code=sha(T/'base55.py'),dataset=sha(T/'batch.json'),
                     reference=sha(T/'reference.json'),parent=reg.EXPECTED,rows=report))
if __name__=='__main__':crossval()

"""V2252 offline policy refinement. Credit assignment has no live inputs or intervention."""
from inputs52 import *
from unittest.mock import patch
from check31 import joint

# The last 12 games stay out of recipe ranking. Each archive duel and its mirror stay together.
FOLDS=[(1,3,5,8,10,11),(2,4,6,7,9,12)]
METHODS={'cover':(0.,.045,1.4),'context':(.55,.045,1.4),'interval':(.85,.045,1.4),
         'measured':(.55,.025,1.0),'observed':(.55,0.,1.4)}
def rate(method):return old.RATE*3*METHODS[method][2]

def host_credit(group):
    # Group comparable choices by the visible pair of animation tokens and legal moves.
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
    stats={k:standardize(group,k) for k in ['A','local','segment','relative','contrast']}
    for d in group:
        def term(k,extra=False,movement=False):
            z=d[k];mean,sd=stats[k]
            v=((z-.70*z.mean()-.30*mean)/sd).clip(-3.,3.)*d['group_w']*d['importance']
            if not movement:v*=d['free_tactic']
            if extra:v*=d['exposure']
            return v/max(abs(v).sum(),1.e-8)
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
        rescale(group,'wt',.88*(1.-h)/len(groups))
        rescale(group,'wm',.12*(1.-h)/len(groups))
        for d in group:d['weight']=d['wt']+d['wm']
    for recent,group in hm.items():
        rescale(group,'weight',h*(1. if len(hm)==1 else .1 if recent else .9))
def stream52(ds,recipe):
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
    with patch.object(cr,"pack",stream52),patch.object(cr,'weight_split',weight),patch.object(cr,'RATE',rate(name)/3/(1.4 if name=='cover' else 1.)):
        result=cr.split_update(net,ds,name,steps)
    assert abs(result[1].param_groups[0]['lr']-rate(name))<1.e-15
    return result

def metrics(net,learn,hold):
    scales={(s,k):standardize([d for d in learn if d['side']==s],k) for s in ROLES for k in ['near','A']}
    rows=[]
    for d in hold:
        ix=d['free_tactic'] if d['side']=='host' else np.ones(len(d['a']),bool)
        change=evaluate(net,d)-d['ref']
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
def fold_run(block):
    runtime()
    spec=lineage()
    net=src.get(BASE)[0].policy
    ds=load_history()
    while not (T/'archive_ref.json').is_file():time.sleep(1)
    ref=read(T/'archive_ref.json')
    assert ref['parent']==reg.EXPECTED and ref['code']==sha(T/'base52.py') and ref['batch']==sha(Y/'batch.json')
    assert len(ds)==len(ref['rows'])
    for d,row in zip(ds,ref['rows']):
        assert key(d)==key(row)
        d['ref']=np.array(row['values'])
        assign(d)
    hold=[d for d in ds if d['version']>=2237 and d['idx'] in FOLDS[block]]
    learn=[d for d in ds if d['version']<2237 or d['idx'] not in FOLDS[block]]
    assert not {key(d)[:2]for d in learn}&{key(d)[:2]for d in hold}
    assert sum(d['side']=='host'for d in hold)==84
    cr.setup(net,learn)
    seed=deepcopy(net.state_dict())
    prepare(learn)
    print('ready',block,flush=True)
    rec=[]
    for name in METHODS:
        net.load_state_dict(seed,strict=True)
        trained,opt,trace=train(net,learn,name,3)
        rows=metrics(net,learn,hold)
        rec.extend([dict(row,mode=name,fold=block)for row in rows])
        torch.save({k:v.detach()for k,v in trained.items()},T/f'cv{block}_{name}.pt')
        print(name,np.mean([r['score']for r in rows if r['role']=='host']),flush=True)
        write(T/f'cv{block}.json',dict(code=sha(__file__),archive=sha(Y/'batch.json'),base_code=sha(T/'base52.py'),rows=rec))
if __name__=='__main__':fold_run(int(sys.argv[1]))

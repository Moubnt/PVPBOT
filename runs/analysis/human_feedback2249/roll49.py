"""Re-estimate the existing direct roll readout on real roll-admissible decisions.
No mask edits. Train only in observed regions where spending stamina to roll
was associated with lower short-horizon cost than the alternatives.
"""
from local49 import *
def make_roll():
    p=T.parent/'human_feedback2248/trial01'
    assert sha(p/'state.pt')==read(p/'fit.json')['state']
    state=torch.load(p/'state.pt',weights_only=True,map_location='cpu')['policy']
    m=nn.Sequential(nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    prefix='defense_roll_readout.net.'
    m.load_state_dict({n[len(prefix):]:v for n,v in state.items() if n.startswith(prefix)})
    return m

ROLL_STEPS=1250
def learn(z,net,block,mode,steps):
    torch.manual_seed(4222)
    train=(~blockmask(z,block))&z['legal'][:,1]
    lift,audit=targets(z,block,True)
    x=torch.from_numpy(z['features'][train,:32].copy())
    logits=torch.from_numpy(z['p'][train,2].copy()).float().clamp(1.e-7,1.-1.e-7).logit()
    for p in net.parameters():p.requires_grad_(True)
    y=net(x).detach()[:,0]
    focus=torch.from_numpy(lift[train]>0)
    assert focus.any() and (~focus).any()
    extra=torch.from_numpy(lift[train]).float()*{'slight':.28,'guarded':.75,'pool':1.35,'middle':1.07}[mode]
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    for step in range(steps):
        if step in (steps*3//4,steps*9//10):opt.param_groups[0]['lr']*=.23
        d=net(x)[:,0]-y
        cost=(d-extra).square()
        outside=(torch.sigmoid(logits+d)-torch.sigmoid(logits)).square()
        loss=cost[focus].mean()*.27+cost[~focus].mean()+24*outside[~focus].mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1])
    psutil.Process().cpu_affinity([16+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for mode in sys.argv[2:] or ('guarded','middle','pool'):
        net=make_roll()
        opt,audit=learn(z,net,block,mode,ROLL_STEPS)
        print(mode,[(v['token'],round(v['margin'],2),round(v['mean_adjustment'],2))for v in audit],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(Path(__file__))),T/'development'/f'roll_{block}_{mode}.pt')

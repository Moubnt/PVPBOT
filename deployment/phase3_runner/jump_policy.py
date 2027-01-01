"""Frozen optional V2231b action distribution. No live I/O or preselected follow-up.
One current local observation supplies both categorical animation identities, their
clocks and the planar separation. No remote clock, intervention, or future move.
"""
import math
def context(row):
    a,b=row['slots']
    if not all(x.get('valid') and x.get('animation_clock_observed') and isinstance(x.get('animation_elapsed_seconds'),(float,int)) for x in (a,b)):
        return None
    d=math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
    feat=[a['animation_internal_id'],float(a['animation_elapsed_seconds']),b['animation_internal_id'],float(b['animation_elapsed_seconds']),d]
    if not all(isinstance(u,(int,float))and math.isfinite(u)for u in feat):return None
    return feat

def family(a):
    # Decode the same animation family as the observation adapter.
    return 'roll' if a in (27110,27111,27112,27113) else a

def kernel(x,c,stage):
    a,t,b,u,d=x
    i,p,j,q,r=c
    # Compact radial basis over observed categories, phases and relative position.
    # An unseen category has no overlap. Aligned source timing is pooled across
    # same-purpose pre-input sources; an exact match also gets its own component.
    if family(b)!=family(j):return 0.
    if stage=='jump':
        age=((u-q)/.205)**2
        space=((d-r)/2.10)**2
        own=1. if i==a else .46
        kind=1. if b==j else .74
        intra=((t-p)/.155)**2 if i==a else 0.
    else:
        age=((u-q)/.34)**2
        space=((d-r)/3.10)**2
        own=float(i==a)
        kind=1.
        intra=((t-p)/.15)**2
    return own*kind*max(0.,1.-age-space-intra)**2

def probability(head,x):
    if not x or not head['centres']:return 0.
    sz=sum(w*kernel(x,c,head['stage'])for c,w in zip(head['centres'],head['coef'],strict=True))
    return -math.expm1(-sz) if sz>0 else 0.

def supported(windows,feat):
    if not feat:return False
    interval=windows.get(str(feat[0]))
    return bool(interval and interval[0]-.0001<=feat[1]<=interval[1]+.0001)

def available(backend,t):
    row=t.row
    inp=row.get('input',{})
    return (t.control_available and not row.get('external_gap') and row.get('mode')=='combat'
        and not inp.get('fault_reason') and not inp.get('maintenance_held')
        and not inp.get('stop_light_commitment') and not inp.get('pending')
        and getattr(backend,'_roll_input_commitment',None) is None
        and not getattr(t.guard_reset_option,'active',None)
        and t.tracker.pending_tactic is None and backend.tactic_confirmation.pending_tactic is None)

def stationary(row):
    held=row['input'].get('held',())
    stamina=row['slots'][0].get('stamina_raw')
    return set(held)<={'space'} and isinstance(stamina,(float,int)) and math.isfinite(stamina) and stamina>=0

def prepare(backend,t,payload,feat):
    # Physical input calibration only. Re-evaluate the native mask below, so
    # unavailable control, prior commitments, stamina and releases keep priority.
    gate=t.gates['actions']['jump']
    if (gate.get('reason')!='cancel_kind_unavailable' or gate.get('status')!='unavailable'
        or gate.get('held') or gate.get('pending') or gate.get('allowed') or not stationary(t.row)
        or not available(backend,t) or not supported(payload['windows'],feat)):
        return False
    if t.effective_slot.get('animation_internal_id')!=feat[0]:return False
    t.gates['actions']['jump']=dict(gate,allowed=True,reason='v2231b_observed_stationary_preinput',
        status='measured',original_reason=gate['reason'],observed_interval=payload['windows'][str(feat[0])])
    return True

def choose(backend,t,mask,payload,feat):
    if not(feat and mask[0] and mask[9] and mask[12] and available(backend,t)):return None,0.
    if mask[24] and stationary(t.row) and supported(payload['windows'],feat):
        return 12,probability(payload['jump'],feat)
    if (mask[15] and t.heavy_scope_proof and t.heavy_scope_proof.get('kind')=='jumping'
        and t.heavy_scope_proof.get('heavy_tap_allowed') and t.heavy_scope_proof.get('expected_animation_id')==27033230):
        from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
        from pvpbot2.heavy_tap_scope import heavy_tap_conditional_blocked
        if not (t.sprint_proof['attackblocked'] or conditional_sprint_attack_blocked(t.sprint_proof,0,0)
                or heavy_tap_conditional_blocked(t.heavy_scope_proof,0)):
            return 3,probability(payload['heavy'],feat)
    return None,0.

def mix(policy,x,masks,deterministic,mode,alpha):
    """Exact mixture with the V2231 joint law. A failed draw still uses all V2231 options."""
    import torch
    from pvpbot2.boundary_ppo import infer_masked_boundary_policy
    m=masks.copy()
    m[:,24]=False
    if not 0<=alpha<1 or len(x)!=1:raise ValueError('invalid branch')
    if alpha==0:
        return infer_masked_boundary_policy(policy,x,action_masks=m,deterministic=deterministic)
    if deterministic or mode not in (3,12) or not (m[0,0]and m[0,9]and masks[0,12+mode]):
        raise ValueError('requires a legal stochastic action')
    if mode==12:
        # No backup mass for a jump. Avoid an unnecessary action sample.
        if torch.rand((),device=x.device).item()<alpha:
            return (torch.tensor([[0,0,12]],device=x.device),policy.predict_values(x),
                    torch.tensor([math.log(alpha)],device=x.device,dtype=x.dtype))
        a,v,lp=infer_masked_boundary_policy(policy,x,action_masks=m,deterministic=False)
        return a,v,lp+math.log1p(-alpha)
    # An ordinary jump-heavy action can already have nonzero base mass.
    # Evaluate the probability of the *chosen* joint action under both components.
    dist=policy.get_distribution(x,action_masks=m)
    a=torch.tensor([[0,0,3]],device=x.device) if torch.rand((),device=x.device).item()<alpha else dist.get_actions(deterministic=False)
    lp=dist.log_prob(a)+math.log1p(-alpha)
    if a.tolist()==[[0,0,3]]:lp=torch.logaddexp(lp,lp.new_full(lp.shape,math.log(alpha)))
    return a,policy.predict_values(x),lp

class Adapter:
    def __init__(self,backend,payload):
        self.backend=backend;self.payload=payload
        t=backend.full_tactic_manager
        first=t.mask;native=backend.action_masks
        self.last=None
        def extend(legacy):
            row=t.row
            if row and t.control_available and t.gates and not row.get('external_gap'):
                prepare(backend,t,payload,context(row))
            return first(legacy)
        def masks():
            self.last=None
            m=native().copy()
            if m.shape!=(28,):raise ValueError('wrong mask')
            mode,alpha=None,0.
            if (m[24]or m[15]) and t.row and t.control_available and backend.current is not None and t.row['read_ended']==backend.current.sampled_at:
                mode,alpha=choose(backend,t,m,payload,context(t.row))
            if mode!=12 or not alpha:m[24]=False
            if alpha:
                t.gates['v2231b_mixture']=dict(source=backend.current.sample_id,
                    action=[0,0,mode],mass=alpha,base_jump_probability=0.,uses_current_observation=True)
                self.last=(backend.current.sample_id,m.copy(),mode,alpha)
            return m
        t.mask=extend
        backend.action_masks=masks
    def infer(self,policy,x,masks,deterministic):
        mode,alpha=None,0.
        if self.last:
            seq,saved,mode,alpha=self.last
            if seq!=self.backend.current.sample_id or not (saved==masks[0]).all():raise ValueError('stale V2231b decision')
        if bool(masks[0,24])!=(mode==12 and alpha>0):raise ValueError('stale jump eligibility')
        return mix(policy,x,masks,deterministic,mode,alpha)

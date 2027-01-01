"""Observable distance/animation interaction -> Light logit; no action rules."""
import hashlib,json
import torch
from torch import nn
from .defense_roll_readout import FEATURE_SPECS, _schema_layout
from .animation_categories import INVALID_TOKEN

VERSION='distance_animation_phase_light_readout_v1'
SELF_FIELDS=tuple(('self_'+name.removeprefix('enemy_'),scale) for name,scale in FEATURE_SPECS if name.startswith('enemy_frame_'))
SELF_FIELDS+=(('self_valid',1.),('self_frame_RightAttack_regular_known',1.),
              ('self_frame_RightAttack_regular_open',1.),('self_frame_RightAttack_regular_time_over_3',1.))

class SpacingLightReadout(nn.Module):
    """Joint 32-unit nonlinear branch; original category embedding is shared.

    Existing weights start with exactly zero contribution. Current distance,
    relative motion, both clocks/windows, own cancel window, and categorical
    self/enemy internal identities enter together. No future labels/HP outcomes.
    """
    def __init__(self,schema,*,device=None,dtype=None):
        super().__init__();base,dimension=_schema_layout(schema)
        count,width=base['short_shape'];offset=(count-1)*width
        names=base['short_names'];spec=FEATURE_SPECS+SELF_FIELDS
        indices=[offset+names.index(n) for n,_ in spec]
        categories=schema['prefix_schema'];tail=categories['appended_names']
        token_indices=[categories['prefix_dimension']+tail.index('animation_history_30_'+actor+'_animation_internal_id_token') for actor in ('self','enemy')]
        self.dimension=dimension
        self.register_buffer('indices',torch.tensor(indices,device=device,dtype=torch.long))
        self.register_buffer('scales',torch.tensor([s for _,s in spec],device=device,dtype=dtype or torch.float32))
        self.register_buffer('token_indices',torch.tensor(token_indices,device=device,dtype=torch.long))
        contract=dict(version=VERSION,schema=schema,fields=list(spec),tokens=token_indices,embedding_dim=8)
        self._digest=list(hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).digest())
        self.register_buffer('fingerprint',torch.tensor(self._digest,device=device,dtype=torch.uint8))
        self.net=nn.Sequential(nn.Linear(len(spec)+16,32,device=device,dtype=dtype),nn.Tanh(),nn.Linear(32,1,device=device,dtype=dtype))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,obs,embedding):
        if obs.ndim!=2 or obs.shape[1]!=self.dimension:raise ValueError('Spacing observation schema mismatch')
        values=obs.index_select(1,self.indices)*self.scales
        if not torch.isfinite(values).all():raise ValueError('Nonfinite spacing observation')
        raw=obs.index_select(1,self.token_indices)
        valid=torch.isfinite(raw)&(raw==raw.floor())&(raw>=0)&(raw<embedding.num_embeddings)
        tokens=torch.where(valid,raw,INVALID_TOKEN).long()
        encoded=embedding(tokens).flatten(start_dim=1)
        return self.net(torch.cat((values,encoded),dim=1))

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        for name in ('indices','scales','token_indices','fingerprint'):
            value=state_dict.get(prefix+name)
            if not isinstance(value,torch.Tensor) or not torch.equal(value.cpu(),getattr(self,name).cpu()):
                raise RuntimeError('Spacing readout saved contract mismatch: '+name)
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

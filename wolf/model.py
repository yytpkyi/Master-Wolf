import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .economy import ArkPolicy
from .placement import PlacementPolicy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/'architecture.json').read_text(encoding='utf8'))

class ThreeCritics(ArkPolicy):
    def __init__(self, spec):
        super().__init__(spec, with_win_heads=True)
        self.extra = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * spec["d"] + 1, 256), nn.GELU(), nn.Linear(256, 1))
            for _ in range(2)])

    def critic(self, encoded):
        return torch.cat([h(encoded) for h in (self.vhead, *self.extra)], dim=1)


class Operator(nn.Module):
    """One row per form. Pool only the effects belonging to that row."""
    def __init__(self,data,roles):
        super().__init__()
        self.roles=roles
        for k in ('panel','skill','traits','bonds'):
            self.register_buffer(k,data[k].clone())
        self.identity=nn.Embedding(len(self.panel),32)
        self.context=nn.Embedding(roles,32)
        self.stats=nn.Linear(self.panel.size(1),32)
        self.cycle=nn.Linear(self.skill.size(1),64)
        self.membership=nn.Linear(26,32)
        self.effect=nn.Sequential(nn.Linear(self.traits.size(-1),128),nn.GELU(),
                                  nn.Linear(128,128),nn.LayerNorm(128))
        self.query=nn.Linear(192,128)
        self.kv=nn.Linear(128,256)
        self.pool=nn.Linear(128,128,bias=False)
        self.fuse=nn.Sequential(nn.Linear(320,256),nn.GELU(),nn.Linear(256,192),nn.LayerNorm(192))

    def forward(self):
        return self.encode(self.identity.weight,self.panel,self.skill,self.bonds,self.traits)

    def encode(self,identity,panel,skill,bonds,traits):
        n=panel.size(0)
        base=torch.cat([identity,self.stats(panel),self.cycle(skill),
                        self.membership(bonds)],-1)
        x=torch.cat([base.expand(self.roles,-1,-1),
                     self.context.weight[:,None].expand(-1,n,-1)],-1)
        mask=traits.ne(0).any(-1)
        values=self.effect(traits)*mask[...,None]
        k,v=self.kv(values).chunk(2,-1)
        logits=(self.query(x).unsqueeze(2)*k).sum(-1)*(128**-.5)
        weights=logits.masked_fill(~mask,-1e4).softmax(-1)*mask
        selected=(weights[...,None]*v).sum(-2)
        features=self.pool(selected)+values.sum(1)
        result=self.fuse(torch.cat([x,features],-1)).flatten(0,1)
        return F.pad(result,(0,0,1,0))

class Economy(ThreeCritics):
    pt_only=True

    def critic(self,encoded):
        parts=super().critic(encoded)
        return parts.sum(-1,keepdim=True) if getattr(self,'inference_only',False) else parts
    def __init__(self,spec,data):
        super().__init__(spec)
        self.operator=Operator(data,2)
        self.register_buffer('lookup',data['econ_index'].clone())
        spec['tensors']=[[k,list(v.shape)] for k,v in self.state_dict().items()
                         if not k.startswith(('operator.','win_heads.','extra.','replacement.')) and k!='lookup']

    def operator_features(self,ids):
        typ=ids[...,0]
        valid=(typ==1)|(typ==2)
        row=self.lookup[typ.clamp(0,2),ids[...,1].clamp(0,312),ids[...,7].clamp(0,26)]
        table=self.observed if hasattr(self,'observed') else self.operator()
        return table[row.masked_fill(~valid,0)]


class Placement(PlacementPolicy):
    def __init__(self,data):
        super().__init__(CONFIG['cfg'])
        self.operator=Operator(data,2)
        self.register_buffer('lookup',data['place_index'].clone())
        self.register_buffer('cached',None,persistent=False)

    @torch.no_grad()
    def freeze_catalog(self):
        fresh=self.operator()
        if self.cached is None:
            self.cached=fresh
        else:
            self.cached.copy_(fresh)

    def operator_features(self,bt,sf):
        # The original 65 category bits are removed. The summon owner coordinates
        # in sf[8:12] are preserved but summons never inherit an operator trait.
        first=sf[...,8:34].argmax(-1)+1
        row=self.lookup[bt['sid'].clamp_min(0),sf[...,1].long().clamp(0,1),first]
        row=row.masked_fill((bt['kind']==3)|~bt['smask'],0)
        table=self.cached if self.cached is not None else self.operator()
        row=row+((bt['kind']==2)&(row!=0)).long()*((table.size(0)-1)//2)
        return torch.cat([sf[...,:34],table[row]],-1)


UPDATES = (243, 266, 276, 332, 328)

def load_pair(update=243):
    if update not in UPDATES:
        raise ValueError(f'Choose a checkpoint from {UPDATES}')
    path = "wolf6.4-328.pt" if update == 328 else f"wolf6-{update}.pt"
    state = torch.load(ROOT/path, map_location='cpu', weights_only=True)
    if state['update'] != update:
        raise ValueError('Checkpoint version mismatch')
    econ, place = state['model'], state['placement']
    data = {k: econ['operator.'+k] for k in ('panel','skill','bonds','traits')}
    data.update(econ_index=econ['lookup'], place_index=place['lookup'])
    m, p = Economy(dict(CONFIG['spec']),data), Placement(data)
    if update == 328:
        # Consolidation uses the single base value head.
        m.extra = nn.ModuleList()
    m.load_state_dict(econ)
    p.load_state_dict(place)
    m.inference_only = True
    return m.eval(), p.eval()

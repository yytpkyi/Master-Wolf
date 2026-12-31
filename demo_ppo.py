"""One local PPO backward pass using illustrative outcomes, no simulator or disk update."""
import json
import math
import torch
from wolf.model import ROOT, load_pair
from wolf.placement import decode
from wolf.local_ppo import local_samples, local_losses

def score(row):
    # Normal wave, rescue disabled. Stack points already include activation and formation weights.
    reserve = min(row['initial'], 3+math.ceil(.5*max(0,row['leader']-1-row['turn'])))
    before, after = row['before'], max(0,row['after'])
    risk = max(0,min(reserve,before)-after)
    return (row['stacks'] - .30*max(0,before-after)/max(1,row['initial'])
            - .05*risk - float(after<=0))

def main():
    torch.manual_seed(243)
    torch.set_num_threads(2)
    _, model = load_pair()
    x = json.loads((ROOT/'example.json').read_text(encoding='utf8'))
    _, _, choices = decode(model, [(x['round'],x['layout'],True)], beam_width=16, sample_count=16)[0]
    # Synthetic scores alternating between two illustrative battle outcomes.
    results = [dict(index=i, result=dict(phase='normal',initial=18,leader=14,turn=x['round'],
                    before=5,after=3 if i%2 else 5,stacks=.09 if i%2 else .02))
               for i in range(len(choices))]
    samples, stats = local_samples([(results,choices)], score_fn=score)
    actor, critic, clipped, entropy = local_losses(model,samples,'cpu')
    loss = .5*(actor+.5*critic)
    loss.backward()
    assert stats['sampledSequences']==16
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print('Synthetic PPO OK | layouts',len(choices),'| steps',len(samples),'| loss',loss.item())

if __name__=='__main__':
    main()

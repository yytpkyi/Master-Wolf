"""Offline regression on synthetic, pre-encoded inputs."""
import argparse
import json
import torch
from wolf.model import ROOT, UPDATES, load_pair
from wolf.economy import features
from wolf.placement import decode

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('--update', type=int, choices=UPDATES, default=243)
    parser.add_argument('--beam', type=int, choices=(16,32), default=16)
    args = parser.parse_args()
    m, p = load_pair(args.update)
    ref = json.loads((ROOT/'reference.json').read_text(encoding='utf8'))[str(args.update)]
    expected = ref[str(args.beam)]
    x = json.loads((ROOT/'example.json').read_text(encoding='utf8'))
    logits, _, _ = m([features(x['economy'])], outcomes=True)
    plan, _, _ = decode(p, [(x['round'], x['layout'], False)], beam_width=args.beam)[0]
    torch.testing.assert_close(logits[0], torch.tensor(ref['logits']), rtol=1e-4, atol=1e-5)
    assert (plan['tiles'], plan['dirs']) == (expected['tiles'], expected['dirs'])
    version = 'Wolf6.4-328' if args.update == 328 else f'Wolf6-{args.update}'
    print(f'master_wolf / {version} B{args.beam} OK | action', logits[0].argmax().item(), '|', plan)

if __name__ == '__main__':
    main()

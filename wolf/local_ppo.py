"""Training excerpt. Pass a battle scoring function and decoded LayoutDecision objects."""
import torch
import numpy as np
from .placement import LayoutBatch

LAMBDAS = (.95,.97,.99)
def gae(steps, immediate, outcome):
    future = [0.]*3
    advantage = [0.]*3
    samples = []
    for step, reward in zip(reversed(steps), reversed(immediate)):
        advantage = [r+n-v+lam*adv for r,n,v,lam,adv in
                     zip(reward,future,step.value,LAMBDAS,advantage)]
        target = [v+a for v,a in zip(step.value,advantage)]
        samples.append((step,sum(advantage),target,outcome))
        future = step.value
    return samples[::-1]


def local_advantages(sequence, reward, group_mean, gae_lambda):
    """Terminal battle reward; anchor the critic at the group's measured mean."""
    baseline = sequence[0].local_value
    values = [group_mean + step.local_value - baseline for step in sequence]
    advantages = []
    next_value = next_advantage = 0.0
    for i in range(len(sequence) - 1, -1, -1):
        immediate = reward if i == len(sequence) - 1 else 0.0
        next_advantage = immediate + next_value - values[i] + gae_lambda * next_advantage
        advantages.append(next_advantage)
        next_value = values[i]
    return list(reversed(advantages))


def local_samples(groups, *, gae_lambda=.95, score_fn, **reward_options):
    """Replay independently sampled sequences, preserving duplicate frequencies."""
    records = []
    groups_used = candidates = 0
    reward_sum = span_sum = 0.0
    beam_scores, random_means, random_bests, paired_means, paired_bests = [], [], [], [], []
    sampled_sequences = 0
    phase_counts = {'normal': 0, 'boss': 0, 'hidden': 0}
    for evaluated, proposals in groups:
        if not evaluated:
            continue
        rewards = [score_fn(row['result'], **reward_options) for row in evaluated]
        sampled = [(score, [seq for seq in proposals[entry['index']][1] if seq])
                   for entry, score in zip(evaluated, rewards)]
        scores = [score for score, seqs in sampled for _ in seqs]
        if not scores:
            continue
        count = len(scores)
        avg = float(np.mean(scores))
        random_means.append(avg)
        random_bests.append(max(scores))
        beam = next((score for entry, score in zip(evaluated, rewards) if entry['index'] == 0), None)
        if beam is not None:
            beam_scores.append(beam)
            paired_means.append(avg)
            paired_bests.append(max(scores))
        sampled_sequences += count
        phase = evaluated[0]['result']['phase']
        groups_used += 1
        phase_counts[phase] += 1
        candidates += len(evaluated)
        reward_sum += avg
        span_sum += max(rewards) - min(rewards)
        for score, sequences in sampled:
            baseline = (sum(scores) - score) / (count - 1) if count > 1 else score
            for seq in sequences:
                weight = 1.0 / (count * len(seq))
                advantages = local_advantages(seq, score, baseline, gae_lambda)
                records.extend((step, adv, weight, phase, score) for step, adv in zip(seq, advantages))
    # Normal, leader and hidden rewards have different scales. Normalize separately
    # from full-episode GAE, weighted by unique candidate/state rather than sequence length.
    stats = {}
    for phase in phase_counts:
        values = [(a, w) for s, a, w, p, _ in records if p == phase and s.has_choice]
        if values:
            aa, ww = np.asarray(values).T
            mean = np.average(aa, weights=ww)
            std = np.sqrt(np.average((aa - mean) ** 2, weights=ww))
            stats[phase] = (mean, max(std, 1e-6))
    samples = [(s, float(np.clip((a - stats[p][0]) / stats[p][1], -5, 5)) if s.has_choice else 0.0, w, target)
               for s, a, w, p, target in records]
    total_weight = sum(w for _, _, w, _ in samples)
    initial_mse = sum(w * (s.local_value - target) ** 2 for s, _, w, target in samples) / max(total_weight, 1e-6)
    choice_weight = sum(w for s, _, w, _ in samples if s.has_choice)
    sample_entropy = sum(w * s.entropy for s, _, w, _ in samples if s.has_choice) / max(choice_weight, 1e-6)
    return samples, {'groups': groups_used, 'candidates': candidates, 'samples': len(samples), 'phaseGroups': phase_counts,
                     'valueMseBefore': initial_mse, 'sampleEntropy': sample_entropy, 'sampledSequences': sampled_sequences,
                     'beamMeanReward': float(np.mean(beam_scores)) if beam_scores else None,
                     'randomMeanReward': float(np.mean(random_means)) if random_means else None,
                     'randomBestReward': float(np.mean(random_bests)) if random_bests else None,
                     'beamVsRandomMean': float(np.mean(np.asarray(beam_scores)-paired_means)) if beam_scores else None,
                     'randomBestVsBeam': float(np.mean(np.asarray(paired_bests)-beam_scores)) if beam_scores else None,
                     'meanReward': reward_sum / max(1, groups_used), 'meanRewardSpan': span_sum / max(1, groups_used)}


def local_losses(model, samples, device):
    steps = [s for s, _, _, _ in samples]
    batch = LayoutBatch([s.observation for s in steps], device)
    ct, cd = batch.positions([(s.cur_t, s.cur_d) for s in steps])
    lpp, lpl, sel, legal, _, local_value = model.distributions(batch, ct, cd, local_value=True)
    row = torch.arange(len(steps), device=device)
    piece = torch.tensor([s.piece for s in steps], device=device)
    td = torch.tensor([s.tile_dir for s in steps], device=device)
    if not (sel[row, piece] & legal[row, piece, td]).all():
        raise RuntimeError('局部站位动作重放时不合法')
    forced = torch.tensor([s.forced_piece for s in steps], device=device)
    old = torch.tensor([s.logp for s in steps], device=device)
    lp = torch.where(forced, 0.0, lpp[row, piece]) + lpl[row, piece, td]
    ratio = (lp - old).clamp(-20, 20).exp()
    adv = torch.tensor([a for _, a, _, _ in samples], device=device)
    weights = torch.tensor([w for _, _, w, _ in samples], device=device)
    targets = torch.tensor([target for _, _, _, target in samples], device=device)
    choice = torch.tensor([s.has_choice for s in steps], device=device)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
    actor_weights = weights * choice
    value_loss = .5 * ((local_value - targets).square() * weights).sum()
    pp = lpp.exp() * sel
    entropy = -(pp * lpp.masked_fill(~sel, 0)).sum(1)
    entropy -= (pp * (lpl.exp() * lpl).masked_fill(~legal, 0).sum(2)).sum(1)
    forced_entropy = -(lpl[row, piece].exp() * lpl[row, piece]).masked_fill(~legal[row, piece], 0).sum(1)
    entropy = torch.where(forced, forced_entropy, entropy)
    return (-(surrogate * actor_weights).sum(), value_loss,
            (((ratio < .8) | (ratio > 1.2)) * actor_weights).sum(), (entropy * actor_weights).sum())

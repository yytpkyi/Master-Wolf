"""Wolf placement policy, adapted from AlphaArk. See upstream/."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import generator as ark
from .heads import WinHeads
BEAM_WIDTH = 16

class PlacementPolicy(ark.Generator):
    def __init__(self, cfg):
        super().__init__(**cfg)
        self.vhead = nn.Sequential(nn.Linear(cfg['d'], cfg['d']), nn.GELU(), nn.Linear(cfg['d'], 1))
        nn.init.zeros_(self.vhead[-1].weight)
        nn.init.zeros_(self.vhead[-1].bias)
        self.win_heads = WinHeads(cfg['d'])
        self.local_vhead = nn.Sequential(nn.Linear(cfg['d'], cfg['d']), nn.GELU(), nn.Linear(cfg['d'], 1))
        nn.init.zeros_(self.local_vhead[-1].weight)
        nn.init.zeros_(self.local_vhead[-1].bias)
        self.token_emb = nn.Embedding(512, 32, padding_idx=0)
        nn.init.zeros_(self.token_emb.weight)

    def distributions(self, batch, ct, cd, *, outcomes=False, local_value=False):
        # Both heads and the critic read the same Transformer encoding. Capture its
        # global token without duplicating the upstream generator's forward pass.
        encoded = []
        hook = self.norm.register_forward_hook(lambda _, __, output: encoded.append(output[:, 0]))
        token_hook = self.idemb.register_forward_hook(lambda _, __, output: output + self.token_emb(batch.token_ids + 1))
        owner_t = ct.gather(1, batch.owner_by_slot.clamp_min(0))
        owner_d = cd.gather(1, batch.owner_by_slot.clamp_min(0))
        owner_board = batch.bt['tiles'].gather(1, owner_t.clamp_min(0))
        owner_placed = (batch.owner_by_slot >= 0) & (owner_t >= 0)
        sf = batch.bt['sf'].clone()
        row = torch.stack((owner_placed.float(), (owner_board // 21).float() / 19,
                           (owner_board % 21).float() / 21, owner_d.float() / 3), -1)
        sf[:, :, 8:12] = torch.where((batch.owner_by_slot >= 0)[..., None],
                                    row * owner_placed[..., None], sf[:, :, 8:12])
        try:
            if hasattr(self, 'operator_features'):
                sf = self.operator_features(batch.bt, sf)
            plog, llog, legal, remaining = super().forward(dict(batch.bt, sf=sf), ct, cd, batch.geo)
        finally:
            hook.remove()
            token_hook.remove()
        # Summons may only be placed after their operator and all other operators.
        owners = batch.owners.clamp_min(0)
        ot, od = ct.gather(1, owners), cd.gather(1, owners)
        ob = batch.bt['tiles'].gather(1, ot.clamp_min(0))
        tiles = batch.bt['tiles']
        dr = tiles[:, None, :] // 21 - ob[:, :, None] // 21
        dc = tiles[:, None, :] % 21 - ob[:, :, None] % 21
        direction = od[:, :, None]
        rr = torch.where(direction == 0, -dc, torch.where(direction == 2, dc, torch.where(direction == 3, -dr, dr)))
        cc = torch.where(direction == 0, dr, torch.where(direction == 2, -dr, torch.where(direction == 3, -dc, dc)))
        index = (rr + 18).clamp(0, 36) * 41 + (cc + 20).clamp(0, 40)
        inside = batch.owner_offsets.flatten(2).gather(2, index.long())
        relation = batch.relations[:, :, None]
        ranged = (relation == 0) | ((relation == 1) & inside) | ((relation == 2) & ~inside)
        is_summon = batch.owners >= 0
        operator_left = (remaining & ~is_summon).any(1, keepdim=True)
        summon_legal = (ot >= 0)[:, :, None] & ranged & ~operator_left[:, :, None]
        legal = legal & (~is_summon[:, :, None, None] | summon_legal[:, :, :, None])
        legal = (legal & batch.xmask).flatten(2)
        sel = remaining & legal.any(2)
        if batch.fixed_order:
            # Do not consume a scarce terrain tile if it would make the remaining
            # mandatory operators impossible to place. Summons are optional.
            operators = remaining & ~is_summon
            pc = batch.bt['fpcls']
            occupied = (ct[:, :, None] == torch.arange(batch.M, device=ct.device)[None, None, :]).any(1)
            free = (batch.bt['tiles'] >= 0) & ~occupied
            terrain = batch.bt['tcls']
            melee = (operators & (pc == 0)).sum(1)[:, None] - (pc == 0).long()
            high = (operators & (pc == 2)).sum(1)[:, None] - (pc == 2).long()
            free_melee = (free & (terrain == 1)).sum(1)[:, None, None] - (terrain[:, None, :] == 1).long()
            free_high = (free & (terrain == 2)).sum(1)[:, None, None] - (terrain[:, None, :] == 2).long()
            feasible = (free_melee >= melee[:, :, None]) & (free_high >= high[:, :, None])
            feasible = feasible & (free.sum(1) >= operators.sum(1))[:, None, None]
            legal = legal & (~operators[:, :, None] | feasible[..., None].expand(-1,-1,-1,4).flatten(2))
            sel = remaining & legal.any(2)
            # Mandatory operators use the first remaining slot; optional summons
            # with no legal tile are skipped, with no learned order action.
            # Avoid boolean Where and in-place logical updates in the ONNX graph.
            eligible = operators | (~operator_left & sel)
            first = eligible & (eligible.long().cumsum(1) == 1)
            sel = sel & first
        else:
            priority = sel & batch.prio
            sel = torch.where(priority.any(1, keepdim=True), priority, sel)
        lpp = ark.masked_logsoftmax(plog.float(), sel, 1)
        lpl = ark.masked_logsoftmax(llog.float().flatten(2), legal | ~sel[:, :, None], 2)
        value = self.vhead(encoded[0]).squeeze(-1)
        result = (lpp, lpl, sel, legal, value)
        if outcomes:
            result += (self.win_heads(encoded[0]),)
        if local_value:
            result += (self.local_vhead(encoded[0]).squeeze(-1),)
        return result


class LayoutObservation:
    """One compact state, shared by all decisions of its placement sequence."""
    def __init__(self, features):
        self.fixed_order = bool(features.get('fixedOrder', False))
        self.data = {k: np.asarray(v) for k, v in features.items() if v is not None and k != 'offsets'}
        d = self.data
        self.slots, self.pieces, self.tiles = len(d['sid']), len(d['fsl']), len(d['tiles'])
        d['tokenIds'] = d.get('tokenIds', np.full(self.slots, -1))
        if np.any(d['tokenIds'] >= 511):
            raise ValueError('召唤物编号超出词表')
        d['owners'] = d.get('owners', np.full(self.pieces, -1))
        d['relations'] = d.get('relations', np.zeros(self.pieces, dtype=np.int64))
        d['ownerBySlot'] = np.full(self.slots, -1, dtype=np.int64)
        d['ownerBySlot'][d['fsl']] = d['owners']
        d['ownerOffsets'] = np.zeros((self.pieces, 37, 41), dtype=bool)
        for i, offsets in enumerate(features.get('offsets', [])):
            for r, c in offsets:
                if -18 <= r <= 18 and -20 <= c <= 20:
                    d['ownerOffsets'][i, r + 18, c + 20] = True
        for k in ('sf', 'gl', 'ecnt', 'geo', 'route'):
            d[k] = d[k].astype(np.float32)
        d['sf'] = d['sf'].reshape(self.slots, -1)
        d['geo'] = d['geo'].reshape(self.pieces, self.tiles, 4, 7)
        d['xm'] = (d['xm'].reshape(self.pieces, self.tiles, 4) if 'xm' in d else
                   np.ones((self.pieces, self.tiles, 4), dtype=bool))
        self.ct = np.where(d['kind'] == 3, d['tok'], -1)
        self.cd = np.where(d['kind'] == 3, d['tokd'], 0)
        pinned = d['fsl'][d['pinned'].astype(bool)]
        self.ct[pinned], self.cd[pinned] = d['ys'][pinned], d['ds'][pinned]


class LayoutBatch:
    def __init__(self, observations, device):
        B = len(observations)
        T = max(o.slots for o in observations)
        P = max(o.pieces for o in observations)
        M = max(o.tiles for o in observations)
        def pad(key, shape, fill=0, dtype=np.int64):
            a = np.full((B, *shape), fill, dtype=dtype)
            for i, o in enumerate(observations):
                v = o.data[key]
                a[(i, *(slice(0, n) for n in v.shape))] = v
            return torch.as_tensor(a, device=device)
        def stack(key, dtype=None):
            return torch.as_tensor(np.stack([o.data[key] for o in observations]), dtype=dtype, device=device)
        bt = {key: pad(key, (T,)) for key in ('sid', 'kind', 'pcls')}
        bt['sf'] = pad('sf', (T, observations[0].data['sf'].shape[-1]), dtype=np.float32)
        bt['smask'] = pad('sid', (T,), fill=-1) >= 0
        bt['gl'], bt['ecnt'] = stack('gl'), stack('ecnt')
        bt['stage'], bt['bossid'] = stack('stage', torch.long), stack('bossid', torch.long)
        bt['fsl'] = pad('fsl', (P,), fill=T)
        bt['fval'] = bt['fsl'] < T
        bt['fpcls'] = ark.gslot(bt['pcls'], bt['fsl'], 1)
        bt['tiles'] = pad('tiles', (M,), fill=-1)
        bt['tcls'] = pad('tcls', (M,))
        bt['route'] = stack('route')  # Rust already includes the padding row at index 19*21.
        bt['st_t'], bt['st_d'] = pad('ys', (T,), fill=-1), pad('ds', (T,))
        self.bt = bt
        self.prio = pad('prio', (P,), dtype=np.bool_)
        self.xmask = pad('xm', (P, M, 4), dtype=np.bool_)
        self.geo = pad('geo', (P, M, 4, 7), dtype=np.float32)
        self.token_ids = pad('tokenIds', (T,), fill=-1)
        self.owners = pad('owners', (P,), fill=-1)
        self.owner_by_slot = pad('ownerBySlot', (T,), fill=-1)
        self.relations = pad('relations', (P,))
        self.owner_offsets = pad('ownerOffsets', (P, 37, 41), dtype=np.bool_)
        self.T, self.P, self.M, self.device = T, P, M, device
        self.fixed_order = observations[0].fixed_order

    def positions(self, states):
        ct = np.full((len(states), self.T), -1, dtype=np.int64)
        cd = np.zeros_like(ct)
        for i, (t, d) in enumerate(states):
            ct[i, :len(t)], cd[i, :len(d)] = t, d
        return torch.as_tensor(ct, device=self.device), torch.as_tensor(cd, device=self.device)


@dataclass
class LayoutDecision:
    observation: LayoutObservation
    round: int
    cur_t: np.ndarray
    cur_d: np.ndarray
    piece: int
    tile_dir: int
    logp: float
    value: float
    has_choice: bool
    forced_piece: bool = False
    paid_refresh_number: int = 0
    local_value: float = 0.0
    entropy: float = 0.0


@torch.no_grad()
def decode_sequences(model, observations, rounds, first_pieces):
    """Sample actions from the policy, optionally conditioning the first piece."""
    device = next(model.parameters()).device
    batch = LayoutBatch(observations, device)
    ct, cd = batch.positions([(o.ct, o.cd) for o in observations])
    all_steps = [[] for _ in observations]
    first = torch.tensor(first_pieces, device=device)
    valid = torch.ones(len(observations), dtype=torch.bool, device=device)
    model.eval()
    for k in range(batch.P):
        lpp, lpl, sel, legal, value, local_value = model.distributions(batch, ct, cd, local_value=True)
        forced = (first >= 0) if k == 0 else torch.zeros_like(valid)
        if k == 0:
            valid = ~forced | sel.gather(1, first.clamp_min(0)[:, None]).squeeze(1)
        active = sel.any(1) & valid
        if not active.any():
            break
        rows = active.nonzero(as_tuple=True)[0]
        i = torch.multinomial(lpp[rows].exp(), 1).squeeze(1)
        i = torch.where(forced[rows], first[rows], i)
        td = torch.multinomial(lpl[rows, i].exp(), 1).squeeze(1)
        lp = torch.where(forced[rows], 0.0, lpp[rows, i]) + lpl[rows, i, td]
        choice = ((legal & sel[:, :, None]).sum((1, 2)) > 1)[rows]
        choice = torch.where(forced[rows], legal[rows, i].sum(1) > 1, choice)
        loc_ent = -(lpl[rows, i].exp() * lpl[rows, i]).masked_fill(~legal[rows, i], 0).sum(1)
        cpu_t, cpu_d = ct.cpu().numpy(), cd.cpu().numpy()
        for b, p, t, logp, v, has_choice, is_forced, lv, ent in zip(rows.tolist(), i.tolist(), td.tolist(), lp.tolist(),
                                                value[rows].tolist(), choice.tolist(), forced[rows].tolist(),
                                                local_value[rows].tolist(), loc_ent.tolist()):
            obs = observations[b]
            all_steps[b].append(LayoutDecision(obs, rounds[b], cpu_t[b, :obs.slots].copy(),
                                               cpu_d[b, :obs.slots].copy(), p, t, logp, v, has_choice, is_forced,
                                               local_value=lv, entropy=ent))
        slot = batch.bt['fsl'][rows, i]
        ct[rows, slot], cd[rows, slot] = td // 4, td % 4
    return [({'tiles': ct[b, :o.slots].tolist(), 'dirs': cd[b, :o.slots].tolist()}, all_steps[b])
            for b, o in enumerate(observations)]


@torch.no_grad()
def layout_key(obs, plan):
    if not all(plan['tiles'][slot] >= 0 for slot, owner in zip(obs.data['fsl'], obs.data['owners']) if owner < 0):
        return None
    token_slots = obs.data['tokenIds'] >= 0
    operators = tuple((t,d) for t,d,token in zip(plan['tiles'],plan['dirs'],token_slots) if not token)
    summons = tuple(sorted((int(owner),int(token),t,d if t >= 0 else 0) for owner,token,t,d in
                           zip(obs.data['ownerBySlot'],obs.data['tokenIds'],plan['tiles'],plan['dirs']) if token >= 0))
    return operators, summons


@torch.no_grad()
def beam_search(model, observations, rounds, width):
    """Keep the highest-probability complete prefixes under the fixed order."""
    device = next(model.parameters()).device
    beams = [[(0.0, obs.ct.copy(), obs.cd.copy(), [], False)] for obs in observations]
    for _ in range(max(obs.pieces for obs in observations) + 1):
        active = [(b, prefix) for b, group in enumerate(beams) for prefix in group if not prefix[4]]
        if not active:
            break
        expanded = [[prefix for prefix in group if prefix[4]] for group in beams]
        for start in range(0, len(active), 32):
            chunk = active[start:start + 32]
            batch = LayoutBatch([observations[b] for b, _ in chunk], device)
            ct, cd = batch.positions([(p[1], p[2]) for _, p in chunk])
            _, logp, sel, legal, value, local_value = model.distributions(batch, ct, cd, local_value=True)
            rows = torch.arange(len(chunk), device=device)
            piece = sel.long().argmax(1)
            location = logp[rows, piece]
            mask = legal[rows, piece] & sel.any(1)[:, None]
            ent = -(location.exp() * location).masked_fill(~mask, 0).sum(1)
            score, td = location.masked_fill(~mask, -torch.inf).topk(min(width, location.shape[1]), dim=1)
            for (b, prefix), op, options, scores, choice_count, v, lv, entropy in zip(
                    chunk, piece.tolist(), td.tolist(), score.tolist(), mask.sum(1).tolist(),
                    value.tolist(), local_value.tolist(), ent.tolist()):
                total, old_t, old_d, steps, _ = prefix
                obs = observations[b]
                if not choice_count:
                    plan = {'tiles': old_t.tolist(), 'dirs': old_d.tolist()}
                    if layout_key(obs, plan) is not None:
                        expanded[b].append((total, old_t, old_d, steps, True))
                    continue
                slot = obs.data['fsl'][op]
                for target, lp in zip(options, scores):
                    if not np.isfinite(lp):
                        continue
                    t, d = old_t.copy(), old_d.copy()
                    t[slot], d[slot] = target // 4, target % 4
                    step = LayoutDecision(obs, rounds[b], old_t, old_d, op, target, lp, v,
                                          choice_count > 1, local_value=lv, entropy=entropy)
                    done = bool((t[obs.data['fsl']] >= 0).all())
                    expanded[b].append((total + lp, t, d, steps + [step], done))
        beams = [sorted(group, key=lambda p: p[0], reverse=True)[:width] for group in expanded]
    result = []
    for b, group in enumerate(beams):
        valid = [p for p in group if layout_key(observations[b], {'tiles': p[1].tolist(), 'dirs': p[2].tolist()}) is not None]
        if not valid:
            # Reject an impossible operator layout so the engine's recorded
            # legal-layout fallback can take over.
            obs = observations[b]
            result.append(({'tiles': obs.ct.tolist(), 'dirs': obs.cd.tolist()}, []))
            continue
        _, t, d, steps, _ = max(valid, key=lambda p: p[0])
        result.append(({'tiles': t.tolist(), 'dirs': d.tolist()}, steps))
    return result


@torch.no_grad()
def decode_fixed(model, requests, beam_width, sample_count, search=beam_search):
    observations = [LayoutObservation(req[1]) for req in requests]
    rounds = [req[0] for req in requests]
    mains = search(model, observations, rounds, beam_width)
    groups = [{} for _ in requests]
    sampled_requests = []
    for b, req in enumerate(requests):
        if len(req) < 3 or not req[2]:
            continue
        key = layout_key(observations[b], mains[b][0])
        # Keep index zero for the beam result even if Rust rejects the layout.
        groups[b][key if key is not None else ('invalid-beam',)] = (mains[b][0], [])
        sampled_requests.extend([b] * sample_count)
    for start in range(0, len(sampled_requests), 32):
        ids = sampled_requests[start:start + 32]
        samples = decode_sequences(model, [observations[b] for b in ids], [rounds[b] for b in ids], [-1] * len(ids))
        for b, (plan, steps) in zip(ids, samples):
            key = layout_key(observations[b], plan)
            if key is None:
                continue
            if key not in groups[b]:
                groups[b][key] = (plan, [])
            groups[b][key][1].append(steps)
    return [(plan, seq, list(groups[b].values())) for b, (plan, seq) in enumerate(mains)]


@torch.no_grad()
def decode(model, requests, *, beam_width=BEAM_WIDTH, sample_count=16):
    """Fixed-order beam mainline and on-policy samples, or legacy joint decode."""
    if requests[0][1].get('fixedOrder', False):
        return decode_fixed(model, requests, beam_width, sample_count)
    observations = [LayoutObservation(req[1]) for req in requests]
    rounds = [req[0] for req in requests]
    mains = decode_sequences(model, observations, rounds, [-1] * len(requests))
    groups = [{} for _ in requests]

    def keep(b, plan, steps):
        obs = observations[b]
        key = layout_key(obs, plan)
        if key is None:
            return
        if key not in groups[b]:
            groups[b][key] = (plan, [])
        groups[b][key][1].append(steps)

    alternatives = []
    for b, req in enumerate(requests):
        if len(req) < 3 or not req[2]:
            continue
        keep(b, *mains[b])
        alternatives.extend((b, i) for i in range(observations[b].pieces)
                            if not observations[b].data['pinned'][i] and observations[b].data['owners'][i] < 0)
    # Bounded batches keep the much wider forced-first search within GPU memory limits.
    size = max(1, min(16, 2 * len(requests)))
    for start in range(0, len(alternatives), size):
        part = alternatives[start:start + size]
        sampled = decode_sequences(model, [observations[b] for b, _ in part], [rounds[b] for b, _ in part], [i for _, i in part])
        for (b, _), (plan, seq) in zip(part, sampled):
            keep(b, plan, seq)
    return [(plan, seq, list(groups[b].values())) for b, (plan, seq) in enumerate(mains)]

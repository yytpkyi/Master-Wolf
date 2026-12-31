# Adapted from AlphaArk v0.3.0 training/train/gen/model.py. See upstream/.
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

NR, NC = 19, 21
G = NR * NC
GEO = 7
DVEC = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]])   # UP RIGHT DOWN LEFT (features.DIRS order)


def rotate(dr, dc):
    """facing-RIGHT offsets -> absolute offsets for the 4 facings (UP, RIGHT, DOWN, LEFT): [..., 4, K] each"""
    a = torch.stack([dc, dr, -dc, -dr], -2)
    b = torch.stack([-dr, dc, dr, -dc], -2)
    return a, b


def gslot(x, fsl, fill):
    """x[b, fsl[b, p]] with fsl == T (padding) -> fill; x [B,T] or [B,T,F]"""
    B, T = x.shape[:2]
    ext = torch.cat([x, torch.full((B, 1) + x.shape[2:], fill, dtype=x.dtype, device=x.device)], 1)
    if x.dim() == 2: return torch.gather(ext, 1, fsl)
    return torch.gather(ext, 1, fsl[..., None].expand(-1, -1, x.shape[2]))


def sslot(x, fsl, v):
    """x with x[b, fsl[b, p]] = v[b, p] (padding entries fsl == T are dropped); x [B,T]"""
    B, T = x.shape
    ext = torch.cat([x, torch.zeros(B, 1, dtype=x.dtype, device=x.device)], 1)
    ext.scatter_(1, fsl, v)
    return ext[:, :T]


class Tables:
    """static tables on the device: range grids, deploy maps, route maps"""
    def __init__(self, D, dev):
        self.rg_off = torch.as_tensor(np.asarray(D['rg_off']), dtype=torch.long, device=dev)    # [NRG, K, 2]
        self.rg_n = torch.as_tensor(np.asarray(D['rg_n']), dtype=torch.long, device=dev)        # [NRG]
        self.dm_tiles = torch.as_tensor(np.asarray(D['dm_tiles']), dtype=torch.long, device=dev)   # [ND, NT]
        self.dm_cls = torch.as_tensor(np.asarray(D['dm_cls']), dtype=torch.long, device=dev)    # [ND, NT]
        self.routes = torch.as_tensor(np.asarray(D['routes']), dtype=torch.float16, device=dev)  # [NRT, G+1, 3]
        self.K = self.rg_off.shape[1]


def geometry(tb, rg, tiles, route):
    """features.encode_cand's 7 geometry features of every piece × deploy tile × facing.
    rg [B,P] range-table rows, tiles [B,NT] board indices (−1 pad), route [B,G+1,3] → [B,P,NT,4,7]"""
    B, P = rg.shape; NT = tiles.shape[1]; K = tb.K
    off = tb.rg_off[rg]; n = tb.rg_n[rg]                                   # [B,P,K,2], [B,P]
    km = torch.arange(K, device=rg.device) < n.unsqueeze(-1)               # [B,P,K]
    a, b = rotate(off[..., 0], off[..., 1])                                # [B,P,4,K]
    tv = tiles.clamp(min=0)
    tr, tc = tv // NC, tv % NC                                             # [B,NT]
    R = tr[:, None, :, None, None] + a[:, :, None]                         # [B,P,NT,4,K]
    Cc = tc[:, None, :, None, None] + b[:, :, None]
    ok = (R >= 0) & (R < NR) & (Cc >= 0) & (Cc < NC) & km[:, :, None, None, :] & (tiles >= 0)[:, None, :, None, None]
    idx = torch.where(ok, R * NC + Cc, torch.full_like(R, G)).view(B, -1)
    v = torch.gather(route, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).view(B, P, NT, 4, K, 3).float()
    gw, gp, fw = v[..., 0], v[..., 1], v[..., 2]
    cov_g = (gw > 0).sum(-1).float(); wsum = gw.sum(-1); prog = gp.amax(-1); cov_f = (fw > 0).sum(-1).float()
    selfv = torch.gather(route, 1, torch.where(tiles >= 0, tiles, torch.full_like(tiles, G)).unsqueeze(-1).expand(-1, -1, 3)).float()   # [B,NT,3]
    on_g = (selfv[..., 0] > 0).float()[:, None, :, None].expand(B, P, NT, 4)
    sp = selfv[..., 1][:, None, :, None].expand(B, P, NT, 4)
    rs = (n.float() / 20)[:, :, None, None].expand(B, P, NT, 4)
    return torch.stack([cov_g / 8, wsum / 16, prog, cov_f / 8, on_g, sp, rs], -1)


class Generator(nn.Module):
    def __init__(s, NB, FS, FG, FE, d=192, L=4, heads=6, dh=96, drop=0.05, beta=1.0, cond_start=0, terrain=0):
        super().__init__()
        s.cfg = dict(NB=NB, FS=FS, FG=FG, FE=FE, d=d, L=L, heads=heads, dh=dh, drop=drop, beta=beta, cond_start=cond_start)
        if terrain: s.cfg['terrain'] = int(terrain)   # only then: a checkpoint without terrain keeps its cfg
        s.cs = int(cond_start)   # variant: the built-in layout as an input (each piece's built-in tile / facing, built-in occupancy of each tile)
        s.idemb = nn.Embedding(NB, 32); s.kemb = nn.Embedding(4, 8)
        s.remb = nn.Embedding(NR + 1, 16); s.cemb = nn.Embedding(NC + 1, 16)     # +1: not on the board
        s.demb = nn.Embedding(5, 8)                                             # 4 facings, 4 = not placed
        s.clsemb = nn.Embedding(3, 8)                                           # tile class 0 pad / melee / ranged
        s.pclsemb = nn.Embedding(3, 8)                                          # piece placement class
        s.piece_in = nn.Sequential(nn.Linear(32 + FS + 8 + 8 + 1 + 16 + 16 + 8 + GEO + s.cs * (16 + 16 + 8), d), nn.GELU(), nn.Linear(d, d))
        s.tile_in = nn.Sequential(nn.Linear(16 + 16 + 8 + 3 + 3 + s.cs * 5, d), nn.GELU(), nn.Linear(d, d))
        if s.cs: s.sremb = nn.Embedding(NR + 1, 16); s.scemb = nn.Embedding(NC + 1, 16); s.sdemb = nn.Embedding(5, 8)
        s.semb = nn.Embedding(16, 16); s.bemb = nn.Embedding(20, 16)
        s.glob_in = nn.Sequential(nn.Linear(FG + FE + 16 + 16 + 2, d), nn.GELU(), nn.Linear(d, d))
        s.typ = nn.Embedding(3, d)                                              # token type: global / piece / tile
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L)
        s.norm = nn.LayerNorm(d)
        s.piece_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        s.pu = nn.Linear(d, dh); s.tv = nn.Linear(d, dh); s.gg = nn.Linear(GEO + 2, dh); s.dd = nn.Embedding(4, dh)
        s.fr = nn.Linear(d, dh); s.bh = nn.Linear(d, dh); s.gc = nn.Linear(d, dh)
        s.place_head = nn.Sequential(nn.LayerNorm(dh), nn.GELU(), nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, 1))
        s.ter = int(terrain)
        if terrain: raise ValueError('Wolf6-243 uses terrain=0')
        if s.ter:   # created last: the other parameters draw the same initial values as without terrain
            s.teremb = nn.Embedding(s.ter, d, padding_idx=0); nn.init.zeros_(s.teremb.weight)
            s.register_buffer('ter_tab', torch.empty(0), persistent=False)
            assert int(s.ter_tab.max()) < s.ter, f'tile-type ids up to {int(s.ter_tab.max())}, the embedding has {s.ter} rows'

    def forward(s, bt, cur_t, cur_d, geo):
        """bt: batch dict (see Data.batch); cur_t [B,T] deploy-tile index of every slot standing on the board (−1 not),
        cur_d [B,T] facing; geo [B,P,NT,4,7] for the fielded slots (bt['fsl']).
        → piece logits [B,P], place logits [B,P,NT,4] (unmasked), legal mask [B,P,NT,4], remaining [B,P]"""
        B, T = cur_t.shape; NT = bt['tiles'].shape[1]; P = bt['fsl'].shape[1]
        dev = cur_t.device
        placed = cur_t >= 0
        ct = cur_t.clamp(min=0)
        board = torch.gather(bt['tiles'], 1, ct)                               # [B,T] board index of the slot's tile
        board = torch.where(placed, board, torch.full_like(board, -1))
        r = torch.where(placed, board // NC, torch.full_like(board, NR)); c = torch.where(placed, board % NC, torch.full_like(board, NC))
        # geometry at the current placement of the fielded slots (tokens / bench: zeros)
        fpos = gslot(cur_t, bt['fsl'], -1)                                     # [B,P] current tile of each fielded piece
        fdir = gslot(cur_d, bt['fsl'], 0)
        gidx = (fpos.clamp(min=0) * 4 + fdir.clamp(min=0))
        gcur = torch.gather(geo.reshape(B, P, NT * 4, GEO), 2, gidx[..., None, None].expand(-1, -1, 1, GEO)).squeeze(2)
        gcur = gcur * ((fpos >= 0) & bt['fval']).float().unsqueeze(-1)
        gsl = torch.zeros(B, T + 1, GEO, device=dev, dtype=gcur.dtype).scatter_add(1, bt['fsl'][..., None].expand(-1, -1, GEO), gcur)[:, :T]
        dirs = torch.where(placed, cur_d, torch.full_like(cur_d, 4))
        px = torch.cat([s.idemb(bt['sid']), bt['sf'], s.kemb(bt['kind']), s.pclsemb(bt['pcls']), placed.float().unsqueeze(-1),
                        s.remb(r), s.cemb(c), s.demb(dirs), gsl], -1)
        if s.cs:   # built-in layout of the fielded pieces (tokens stand where they stand)
            sp = bt['st_t'] >= 0
            sb = torch.where(sp, torch.gather(bt['tiles'], 1, bt['st_t'].clamp(min=0)), torch.full_like(bt['st_t'], -1))
            sr = torch.where(sp, sb // NC, torch.full_like(sb, NR)); sc = torch.where(sp, sb % NC, torch.full_like(sb, NC))
            px = torch.cat([px, s.sremb(sr), s.scemb(sc), s.sdemb(torch.where(sp, bt['st_d'], torch.full_like(bt['st_d'], 4)))], -1)
        hp = s.piece_in(px)
        # tiles: occupancy and the pieces facing into / backing onto them
        tiles = bt['tiles']; tvalid = tiles >= 0
        occ = torch.zeros(B, NT + 1, device=dev).scatter_add(1, torch.where(placed, cur_t, torch.full_like(cur_t, NT)), placed.float())[:, :NT]
        tr = torch.where(tvalid, tiles // NC, torch.full_like(tiles, NR)); tc = torch.where(tvalid, tiles % NC, torch.full_like(tiles, NC))
        dv = DVEC.to(dev)[cur_d.clamp(0, 3)]                                    # [B,T,2]
        fb = torch.where(placed, (r + dv[..., 0]) * NC + (c + dv[..., 1]), torch.full_like(r, -9))   # front tile (board index)
        bb_ = torch.where(placed, (r - dv[..., 0]) * NC + (c - dv[..., 1]), torch.full_like(r, -9))
        into = (fb[:, None, :] == tiles[:, :, None]).float().sum(-1) * tvalid.float()
        back = (bb_[:, None, :] == tiles[:, :, None]).float().sum(-1) * tvalid.float()
        rt = torch.gather(bt['route'], 1, torch.where(tvalid, tiles, torch.full_like(tiles, G)).unsqueeze(-1).expand(-1, -1, 3)).float()
        tx = torch.cat([s.remb(tr), s.cemb(tc), s.clsemb(bt['tcls']), rt[..., :1] / 8, rt[..., 1:2], rt[..., 2:3] / 8, occ.unsqueeze(-1), into.unsqueeze(-1), back.unsqueeze(-1)], -1)
        if s.cs:   # tile held in the built-in layout, and its facing there
            socc = torch.zeros(B, NT + 1, 5, device=dev).scatter_add(1, torch.where(bt['st_t'] >= 0, bt['st_t'], torch.full_like(bt['st_t'], NT))[..., None].expand(-1, -1, 5),
                                                                    F.one_hot(torch.where(bt['st_t'] >= 0, bt['st_d'], torch.full_like(bt['st_d'], 4)), 5).float())[:, :NT]
            tx = torch.cat([tx, socc[..., :4], socc[..., :4].sum(-1, keepdim=True)], -1)
        ht = s.tile_in(tx)
        if s.ter:   # terrain of each deploy tile (padding tiles: none)
            ht = ht + s.teremb(torch.where(tvalid, s.ter_tab[bt['stage'][:, None], tiles.clamp(min=0)], torch.zeros_like(tiles))).to(ht.dtype)
        nf = bt['fval'].float().sum(1, keepdim=True); npl = ((fpos >= 0) & bt['fval']).float().sum(1, keepdim=True)
        hg = s.glob_in(torch.cat([bt['gl'], bt['ecnt'], s.semb(bt['stage']), s.bemb(bt['bossid']), nf / 10, npl / 10], -1)).unsqueeze(1)
        x = torch.cat([hg + s.typ.weight[0], hp + s.typ.weight[1], ht + s.typ.weight[2]], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), bt['smask'] == 0, ~tvalid], 1)
        h = s.norm(s.enc(x, src_key_padding_mask=pad))
        h_g, h_p, h_t = h[:, 0], h[:, 1:1 + T], h[:, 1 + T:]
        hf = gslot(h_p, bt['fsl'], 0.0)                                       # [B,P,d] fielded pieces
        plog = s.piece_head(torch.cat([hf, h_g[:, None].expand(-1, P, -1)], -1)).squeeze(-1)
        # occupant in front of / behind tile j when facing dd: hidden state of the slot standing there
        slot_at = torch.full((B, NT + 1), T, dtype=torch.long, device=dev)
        slot_at.scatter_(1, torch.where(placed, cur_t, torch.full_like(cur_t, NT)), torch.arange(T, device=dev).expand(B, T).clone())
        slot_at[:, NT] = T
        # board index -> deploy-tile index lookup per state
        lut = torch.full((B, G + 1), NT, dtype=torch.long, device=dev)
        lut.scatter_(1, torch.where(tvalid, tiles, torch.full_like(tiles, G)), torch.arange(NT, device=dev).expand(B, NT).clone())
        lut[:, G] = NT
        trr = tr[:, :, None]; tcc = tc[:, :, None]
        D4 = DVEC.to(dev)
        def nb(sign):
            rr = trr + sign * D4[:, 0]; cc = tcc + sign * D4[:, 1]                  # [B,NT,4]
            okb = (rr >= 0) & (rr < NR) & (cc >= 0) & (cc < NC) & tvalid[:, :, None]
            bi = torch.where(okb, rr * NC + cc, torch.full_like(rr, G))
            ti = torch.gather(lut, 1, bi.view(B, -1)).view(B, NT, 4)              # deploy-tile index or NT
            si = torch.gather(slot_at, 1, ti.view(B, -1)).view(B, NT, 4)          # slot or T
            hp_pad = torch.cat([h_p, torch.zeros(B, 1, h.shape[-1], device=dev, dtype=h_p.dtype)], 1)
            hh = torch.gather(hp_pad, 1, si.view(B, -1, 1).expand(-1, -1, h.shape[-1])).view(B, NT, 4, -1)
            return hh, (si < T).float()
        hfr, ofr = nb(1); hbh, obh = nb(-1)
        gfeat = torch.cat([geo, ofr[:, None, :, :, None].expand(B, P, NT, 4, 1), obh[:, None, :, :, None].expand(B, P, NT, 4, 1)], -1)
        z = (s.pu(hf)[:, :, None, None] + s.tv(ht)[:, None, :, None] + s.gg(gfeat) + s.dd.weight[None, None, None]
             + (s.fr(hfr) + s.bh(hbh))[:, None] + s.gc(h_g)[:, None, None, None])
        llog = s.place_head(z).squeeze(-1)                                     # [B,P,NT,4]
        # legality: free deploy tile, class-compatible, the piece not placed yet
        pc = bt['fpcls']                                                        # [B,P]
        tcl = bt['tcls']                                                        # [B,NT] 0 pad 1 melee 2 ranged
        comp = ((pc[:, :, None] == 1) & (tcl[:, None] > 0)) | ((pc[:, :, None] == 0) & (tcl[:, None] == 1)) | ((pc[:, :, None] == 2) & (tcl[:, None] == 2))
        free = occ < 0.5
        remaining = bt['fval'] & (fpos < 0)
        legal = (comp & free[:, None] & remaining[:, :, None])[..., None].expand(B, P, NT, 4)
        return plog, llog, legal, remaining


def masked_logsoftmax(x, m, dim):
    x = x.masked_fill(~m, -1e9)
    return torch.log_softmax(x, dim)


def step_logprobs(plog, llog, legal, remaining):
    B, P, NT, _ = llog.shape
    lpp = masked_logsoftmax(plog.float(), remaining, 1)                              # [B,P]
    lm = legal.reshape(B, P, NT * 4)
    lpl = masked_logsoftmax(llog.float().reshape(B, P, NT * 4), lm | ~remaining[:, :, None], 2)   # rows of placed pieces: dummy
    return lpp, lpl

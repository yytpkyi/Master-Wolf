use crate::data::{BId, CId, Data};
use crate::econ::{attn, cands::{self, Act, Cand, Ctx}, encode::St, score::ScoreOut};
use crate::env::{self, Cfg, Shared};
use crate::game::{Game, Key, Kind, Phase};
use crate::pool::SharedPool;
use crate::rng::{derive_seed, Rng};
use crate::teach::{self, SimCtx};
use crate::training_bridge::{ask, read, send, wolf_teacher};
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Default)]
struct ShopAudit {
    // One exposure per shop slot per roll, including a new look after a round change.
    slots: Vec<Option<(CId, bool)>>,
    tiers: std::collections::BTreeMap<i64, [usize; 3]>,
    levels: Vec<i64>,
    legal_levels: usize,
    decisions: usize,
    spent: [f64; 4],
}

impl ShopAudit {
    fn observe(&mut self, g: &Game, choices: &[Cand]) {
        self.decisions += 1;
        self.slots.resize(g.shop.slots.len(), None);
        for (i, slot) in g.shop.slots.iter().enumerate() {
            let Some(card) = slot.as_ref().filter(|p| p.kind == Kind::Chess && !p.sold) else {
                self.slots[i] = None;
                continue;
            };
            if self.slots[i].map(|s| s.0) != Some(card.id) {
                self.tiers.entry(g.d.chess_tier(card.id)).or_default()[0] += 1;
                self.slots[i] = Some((card.id, false));
            }
        }
        for c in choices {
            match &c.act {
                Act::Level => self.legal_levels += 1,
                Act::Buy(i) => if let Some((id, legal)) = &mut self.slots[*i] {
                    if !*legal {
                        self.tiers.entry(g.d.chess_tier(*id)).or_default()[1] += 1;
                        *legal = true;
                    }
                },
                _ => {}
            }
        }
    }
}

#[derive(Default)]
struct Pressure {
    curriculum_life: Option<i64>,
    level_bias: Option<f32>,
    courtyard_bias: f32,
    focus_layout: bool,
    course: Vec<String>,
    attended: u8,
    course_round: i64, swap_round:i64,
    course_stat: Value,
    support_mult: u8,
    support_end: Value, geometry:Value, visits:std::collections::BTreeMap<String,u8>, mu_step:usize, mu_count:usize, mu_pending:Vec<(u32,usize)>, mu_hits:Vec<usize>,
    pair_bonds: Value,
    leith_banned: bool,
    tracked: std::collections::BTreeMap<u32,(String,i64,bool)>,
    usage: Vec<Value>,
    shop_audit: ShopAudit,
    shop_report: Value,
    purchases: Vec<CId>,
    elites: std::collections::BTreeSet<CId>,
    owned: std::collections::BTreeSet<CId>,
    battle_start: Value,
    courtyard_mask: u8,
    courtyard_field: u8,
    roster: Value,
    native_rng: Option<Rng>,
    // Keep one compact wire representation per action, not a tree per scalar.
    native_rows: Vec<String>,
    native_seconds: f64,
    train: bool,
    parity: bool,
    joint_layout: bool,
    learn_summons: bool,
    local_normal_fraction: f64,
    local_boss_fraction: f64,
    local_groups: usize,
    local_valid: usize,
    local_failed: usize,
    copies: bool,
    forced_first: bool,
    require_deployment: bool,
    diagnose_core: bool,
    diagnose_leader: bool,
    layout_diagnoses: Vec<Value>,
    rescue_wave_copies: usize,
    teammates: Vec<VirtualTeammate>,
    teammates_after_prep: Vec<usize>,
    teammate_minor_only_cards: i64,
    added: usize,
    cleared: usize,
    spawned: usize,
    last_spawn: f64,
    paid: i64,
    field_actions: usize,
    reserve_deploys: usize,
    end_blocked: usize,
    vacancies: usize,
    bench: usize,
    can_field_at_end: bool,
    prep_end: &'static str,
    layout_candidates: usize,
    layout_fallback: bool,
    auto_summons: usize,
    learned_summons: usize,
    available_summons: usize,
    funds: f64,
    events: Vec<Value>,
    operation_start_layers: Option<Value>,
}

struct VirtualPiece {
    id: CId,
    copies: i64,
}

/// Only public-pool holdings and basic shop operations, without simulating combat or effects.
struct VirtualTeammate {
    rng: Rng,
    core_bond: Option<BId>,
    minor_bonds: Vec<BId>,
    upgrade_delay: i64,
    level: i64,
    upgrade_price: f64,
    funds: f64,
    shop: Vec<Option<CId>>,
    frozen: bool,
    pieces: Vec<VirtualPiece>,
}

impl VirtualTeammate {
    fn new(g: &Game, seat: usize) -> Self {
        let mut rng = Rng::new(derive_seed(g.seed, &format!("pressure-teammate:{seat}")));
        let eligible = g.d.bond_ids.iter().copied().filter(|&b| {
            let bond = g.d.bond(b);
            (!bond.is_core || bond.weight > 0.0) && !g.disabled_bonds.contains(&b)
                && !g.static_inactive_bonds.contains(&b)
                && g.pool.order.iter().any(|&id| g.d.ch(id).bonds.contains(&b))
        });
        let (cores, mut minors): (Vec<_>, Vec<_>) = eligible.partition(|&b| g.d.bond(b).is_core);
        let core_bond = rng.pick_idx(cores.len()).map(|i| cores[i]);
        let upgrade_delay = rng.int(3.0) as i64;
        let mut minor_rng = Rng::new(derive_seed(g.seed, &format!("pressure-teammate-minor:{seat}")));
        let weights: Vec<_> = minors.iter().map(|&b| {
            g.pool.order.iter().filter(|&&id| {
                let bonds = &g.d.ch(id).bonds;
                bonds.contains(&b) && core_bond.is_some_and(|core| bonds.contains(&core))
            }).count() as f64
        }).collect();
        let mut minor_bonds = Vec::with_capacity(3);
        // Favor one minor bond supported by the chosen core, then two independent minor bonds.
        if let Some(i) = minor_rng.weighted_idx(&weights).or_else(|| minor_rng.pick_idx(minors.len())) {
            minor_bonds.push(minors.swap_remove(i));
        }
        for _ in 0..2 {
            if let Some(i) = minor_rng.pick_idx(minors.len()) {
                minor_bonds.push(minors.swap_remove(i));
            }
        }
        Self { rng, core_bond, minor_bonds, upgrade_delay, level: 1, upgrade_price: g.d.upgrade_base(1).unwrap_or(0.0),
            funds: 0.0, shop: Vec::new(), frozen: false, pieces: Vec::new() }
    }

    fn roll_shop(&mut self, d: &Data, pool: &SharedPool, keep_frozen: bool) {
        self.shop.resize(d.shop_slots(self.level).0 as usize, None);
        for slot in &mut self.shop {
            if !keep_frozen || slot.is_none() {
                *slot = pool.roll(&mut self.rng, self.level, None, None);
            }
        }
        self.frozen = false;
    }

    fn bond_bonus(&self, d: &Data, id: CId) -> f64 {
        let bonds = &d.ch(d.base_chess(id)).bonds;
        let core_bonus = if self.core_bond.is_some_and(|b| bonds.contains(&b)) { 2.5 } else { 0.0 };
        core_bonus + 1.5 * self.minor_bonds.iter().filter(|b| bonds.contains(b)).count() as f64
    }

    fn normal_count(&self, d: &Data, id: CId) -> i64 {
        self.pieces.iter().filter(|p| !d.ch(p.id).is_golden && d.base_chess(p.id) == id).count() as i64
    }

    fn piece_value(&self, d: &Data, id: CId) -> f64 {
        let merge_bonus = if d.ch(id).is_golden { 5.0 } else { (self.normal_count(d, id) - 1).max(0) as f64 * 2.0 };
        d.chess_tier(id) as f64 + self.bond_bonus(d, id) + merge_bonus
    }

    // An offer may replace a weaker holding when all deployment and bench slots are occupied.
    fn offer(&self, d: &Data, id: CId, capacity: usize) -> Option<(f64, Option<usize>, bool)> {
        let normal = self.normal_count(d, id);
        let need = d.merge_count(id);
        let completes = need > 1 && d.golden_chess(id).is_some() && normal + 1 >= need;
        let bond_bonus = self.bond_bonus(d, id);
        let field_full = self.pieces.len() >= d.deploy_cap() as usize;
        if field_full && normal == 0 && bond_bonus == 0.0
            && d.chess_tier(id) < (self.level - 1).max(3) { return None; }
        let score = d.chess_tier(id) as f64 + bond_bonus
            + 3.0 * normal as f64 + if completes { 8.0 } else { 0.0 };
        if self.pieces.len() < capacity { return Some((score, None, completes)); }
        let (weak, value) = self.pieces.iter().enumerate()
            .filter(|(_, p)| d.base_chess(p.id) != id)
            .map(|(i, p)| (i, self.piece_value(d, p.id)))
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        (score > value + 1.0).then_some((score, Some(weak), completes))
    }

    fn sell(&mut self, d: &Data, pool: &mut SharedPool, index: usize) {
        let piece = self.pieces.swap_remove(index);
        pool.give(d.base_chess(piece.id), piece.copies as f64);
        self.funds += d.sell_price(piece.id).round().max(0.0);
    }

    fn buy(&mut self, d: &Data, pool: &mut SharedPool, index: usize) {
        let id = self.shop[index].take().expect("virtual shop card");
        self.funds -= d.chess_price(id).round().max(0.0);
        // The real shop reserves copies on purchase, and already displayed cards can overdraw the pool.
        let mut copies = pool.take(id, 1.0, true);
        let need = d.merge_count(id);
        if let Some(golden) = d.golden_chess(id).filter(|_| need > 1 && self.normal_count(d, id) + 1 >= need) {
            for _ in 1..need {
                let pos = self.pieces.iter().position(|p| p.id == id).expect("normal merge copy");
                copies += self.pieces.swap_remove(pos).copies;
            }
            copies += pool.take(id, (d.golden_copies() - copies).max(0) as f64, true);
            self.pieces.push(VirtualPiece { id: golden, copies });
        } else {
            self.pieces.push(VirtualPiece { id, copies });
        }
    }

    fn operate(&mut self, d: &Data, pool: &mut SharedPool, round: i64) {
        self.funds = d.income(round).trunc().max(0.0);
        if round > 1 { self.upgrade_price = (self.upgrade_price - 1.0).max(0.0); }
        self.roll_shop(d, pool, self.frozen);
        let bench = d.economy["benchSize"].as_u64().unwrap_or(crate::game::HAND_SIZE as u64) as usize;
        let capacity = d.deploy_cap() as usize + bench;
        let target_level = (1 + (round - self.upgrade_delay).max(0) / 2).min(d.max_shop_level());
        let refresh_price = d.refresh_price();
        // A bounded prep is sufficient even for zero-cost offers or repeated buy/sell cycles.
        for _ in 0..64 {
            let mut best = None;
            let mut wanted_unaffordable = false;
            for (index, slot) in self.shop.iter().enumerate() {
                let Some(id) = *slot else { continue; };
                let Some((score, sale, completes)) = self.offer(d, id, capacity) else { continue; };
                let sale_value = sale.map(|i| d.sell_price(self.pieces[i].id).round().max(0.0)).unwrap_or(0.0);
                if self.funds + sale_value < d.chess_price(id).round().max(0.0) {
                    wanted_unaffordable |= completes || self.bond_bonus(d, id) > 0.0;
                    continue;
                }
                if best.as_ref().is_none_or(|&(_, old, _, _)| score > old) {
                    best = Some((index, score, sale, completes));
                }
            }
            let can_upgrade = self.level < target_level && self.funds >= self.upgrade_price;
            let ready_to_upgrade = self.pieces.len() >= (round as usize + 1).min(d.deploy_cap() as usize)
                || self.upgrade_price <= 1.0;
            let merge_available = best.is_some_and(|(_, _, _, completes)| completes);
            if can_upgrade && !merge_available && (ready_to_upgrade || best.is_none()) {
                self.funds -= self.upgrade_price;
                self.level += 1;
                self.upgrade_price = d.upgrade_base(self.level).unwrap_or(0.0);
                self.shop.resize(d.shop_slots(self.level).0 as usize, None);
            } else if let Some((index, _, sale, _)) = best {
                if let Some(i) = sale { self.sell(d, pool, i); }
                self.buy(d, pool, index);
            } else if wanted_unaffordable {
                self.frozen = true;
                break;
            } else if self.funds >= refresh_price {
                self.funds -= refresh_price;
                self.roll_shop(d, pool, false);
            } else { break; }
        }
        if !self.frozen { self.shop.fill(None); }
    }
}

thread_local! {
    static STATE: RefCell<Option<Pressure>> = const { RefCell::new(None) };
}

pub fn active() -> bool { STATE.with(|s| s.borrow().is_some()) }

fn training_life() -> Option<i64> {
    STATE.with(|s| s.borrow().as_ref().and_then(|p| p.curriculum_life))
}

pub(crate) fn initial_life(default: i64) -> i64 {
    training_life().unwrap_or(default)
}

pub(crate) fn policy_life(g: &Game) -> f64 {
    match training_life() {
        Some(hp) if hp > 18 && g.round < g.d.boss_round() => g.lp * 18.0 / hp as f64,
        _ => g.lp,
    }
}

pub(crate) fn leader_life(remaining: f64) -> f64 {
    if training_life().is_some() { remaining.min(18.0) } else { remaining }
}

// Shared SP drafts only. Keep the original card indices for Act::Card and apply_card.
pub(crate) fn draft_taken(seed: u32, round: i64, solo: bool, count: usize) -> Vec<usize> {
    if solo || count != 6 || !active() { return Vec::new(); }
    let mut rng = Rng::new(derive_seed(seed, &format!("pressure-draft:{round}")));
    // Our seat is uniform among four. Only earlier seats can affect our choice.
    let earlier = rng.int(4.0) as usize;
    let mut indices: Vec<_> = (0..count).collect();
    rng.shuffle(&mut indices);
    indices.truncate(earlier);
    indices
}

#[cfg(test)]
#[test]
fn pressure_draft_isolated() {
    assert!(draft_taken(1, 3, false, 6).is_empty());
    STATE.with(|s| *s.borrow_mut() = Some(Pressure::default()));
    let mut seen = [false; 4];
    for seed in 0..128 {
        let taken = draft_taken(seed, 3, false, 6);
        assert_eq!(taken, draft_taken(seed, 3, false, 6));
        seen[taken.len()] = true;
        assert_eq!((0..6).filter(|i| !taken.contains(i)).count(), 6-taken.len());
        assert!(draft_taken(seed, 3, true, 6).is_empty());
        assert!(draft_taken(seed, 3, false, 3).is_empty());
    }
    STATE.with(|s| *s.borrow_mut() = None);
    assert_eq!(seen, [true; 4]);
}

pub fn forced_first() -> bool {
    STATE.with(|s| s.borrow().as_ref().is_some_and(|p| p.forced_first))
}

include!("wolf_decision.rs");



fn center_geometry(g:&Game)->Value{
    json!(g.board.v.iter().filter(|(_,p)|p.kind==Kind::Chess).map(|(k,p)|
            json!([p.uid,g.d.ch(g.d.base_chess(p.id)).name,g.d.ch(p.id).is_golden,k.0,k.1,
                p.dir.unwrap_or(crate::game::Dir::Right).as_str(),
                crate::bonds::piece_bonds(g.d,p).into_iter().map(|b|g.d.bond(b).id.clone()).collect::<Vec<_>>()])).collect::<Vec<_>>())
}
fn aligned_center(g:&Game)->bool{
    let fronts=|name:&'static str|g.board.v.iter().filter_map(move |(k,p)|{
        if cname(g,p)!=name{return None}
        let tile=crate::game::front_of(k.0,k.1,p.dir?);
        g.board.get(tile).filter(|q|q.kind==Kind::Chess).map(|_|tile)
    });
    fronts("华法琳").any(|t|fronts("阿米娅").chain(fronts("凛御银灰")).any(|x|x==t))
}

fn cname<'a>(g:&'a Game,p:&crate::game::Piece)->&'a str{
    if p.kind!=Kind::Chess {""}else{g.d.ch(g.d.base_chess(p.id)).name.as_str()}
}
fn mu_check(g:&mut Game,decision:bool){
    STATE.with(|cell|{
        let mut state=cell.borrow_mut();
        let Some(s)=state.as_mut() else{return};
        let origin=s.mu_step.saturating_sub(1);
        s.mu_count+=g.mu_grants.len();
        s.mu_pending.extend(g.mu_grants.drain(..).map(|uid|(uid,origin)));
        s.mu_pending.retain(|&(uid,step)|{
            if g.visible_items().any(|it|it.uid==uid) {
                s.mu_hits.push(step);
                false
            } else {true}
        });
        if decision{s.mu_step+=1}
    });
}
fn route(s:&Pressure)->bool{s.course.first().is_some_and(|x|x=="K")}
fn center(n:&str)->bool{matches!(n,"空弦"|"霍尔海雅"|"佩佩")}
fn mark_route(g:&Game,s:&mut Pressure){
    let on=|n:&str|g.board.v.iter().any(|(_,p)|cname(g,p)==n);
    let played=g.board.v.iter().any(|(_,p)|center(cname(g,p)));
    let held=played||g.hand.iter().flatten().any(|p|center(cname(g,p)));
    let required=s.attended<3 && Some(g.round)!=g.d.hidden_round();
    s.course_stat=json!([format!("谢拉格/{}",s.course[1]),held,played,required,s.attended]);
    if Some(g.round)!=g.d.hidden_round() && s.course_round!=g.round{
        s.course_round=g.round;
        if played{s.attended=s.attended.saturating_add(1)}
        for n in ["华法琳","凛御银灰","阿米娅","Mon3tr"]{
            if on(n){*s.visits.entry(n.to_owned()).or_default()+=1}
        }
    }
}
fn route_weight(g:&Game,s:&Pressure,a:&Act)->Option<u8>{
    let board=||g.board.v.iter().map(|(_,p)|p);
    let all=||board().chain(g.hand.iter().flatten());
    let core=Some(g.round)==g.d.hidden_round();
    let lap="荒芜拉普兰德";
    let weight=|n:&str|->Option<u8>{
        if n==lap{return Some(30)}
        if core{return None}
        if n==s.course[1]{return Some(30)}
        match n{
            "空弦"|"佩佩"|"霍尔海雅"|"华法琳"|"阿米娅"|"Mon3tr"|"耶拉"|"缪尔赛思"=>Some(20),
            "凛御银灰"=>Some(30),"承曦格雷伊"=>Some(10),
            "魔王" if all().any(|p|cname(g,p)=="凛御银灰")=>Some(20),_=>None
        }
    };
    match a{
        Act::Buy(_)|Act::Offer(_)=>{
            let (k,id)=selectable(g,a)?;
            if k==Kind::Chess{
                let n=g.d.ch(g.d.base_chess(id)).name.as_str();
                if all().any(|p|cname(g,p)==n && (n!="华法琳"||!g.d.ch(p.id).is_golden)){return None}
                return weight(n)
            }
            if k==Kind::Item && (gear(g,6,id)>0 || !core && gear(g,4,id)>0)
                && !g.visible_items().any(|x|x.id==id){return Some(10)}
        }
        Act::Field(u)=>{
            let n=cname(g,g.hand.iter().flatten().find(|p|p.uid==*u)?);
            if !matches!(n,"耶拉"|"缪尔赛思"|"承曦格雷伊") && !board().any(|p|cname(g,p)==n){return weight(n)}
        }
        Act::Equip(it,u,slot)=>{
            let p=all().find(|p|p.uid==*u)?;
            let n=cname(g,p);
            if core && n!=lap{return None}
            let item=g.visible_items().find(|x|x.uid==*it)?.id;
            let id=match n{
                "荒芜拉普兰德"|"空弦"|"佩佩"=>6,"霍尔海雅"=>4,
                "魔王" if g.visible_items().filter(|x|x.id==item).count()>1=>{
                    if g.d.it(item).give_bond.as_deref()==Some("preciShip"){return Some(10)}
                    4
                },_=>return None
            };
            let k=gear(g,id,item);
            if k==0 || p.items.iter().any(|x|gear(g,id,x.id)==k) ||
                slot.is_some_and(|j|gear(g,id,p.items[j].id)!=0){return None}
            let second=p.items.iter().any(|x|gear(g,id,x.id)!=0);
            return Some(if n=="魔王"{10}else if n==lap || n==s.course[1]{if second{60}else{30}}else if second{50}else{20})
        }
        _=>{}
    }
    None
}
// The hard K course uses only legal, visible candidates. Leave at least one
// action even when the hand is full or a mandatory deployment cannot fit.
fn kj_mask(g:&Game,core:bool,choices:&mut Vec<Cand>)->bool{
    const LAP:&str="荒芜拉普兰德";
    const SILVER:&str="凛御银灰";
    let mut roster:Vec<_>=g.board.v.iter().map(|(_,p)|(p,true))
        .chain(g.hand.iter().flatten().map(|p|(p,false)))
        .filter(|(p,_)|p.kind==Kind::Chess).collect();
    let bits=|p:&crate::game::Piece|p.items.iter().fold(0u8,|a,it|a|gear(g,6,it.id));
    let kj=g.d.bid("kjeragShip").expect("Kjerag bond");
    let member=|p:&crate::game::Piece|crate::bonds::piece_bonds(g.d,p).contains(&kj);
    let lap=roster.iter().copied().filter(|(p,_)|cname(g,p)==LAP)
        .max_by_key(|(p,on)|(bits(p)==3,*on,bits(p).count_ones(),g.d.ch(p.id).is_golden));
    let silver=roster.iter().copied().find(|(p,_)|cname(g,p)==SILVER);
    let have=lap.map_or(0,|(p,_)|bits(p));
    let target=lap.map(|(p,_)|p.uid);
    let visible=|uid|g.visible_items().find(|x|x.uid==uid).map_or(0,|x|gear(g,6,x.id));
    let missing=|k:u8|k!=0 && have&k==0;
    let keep_slot=|p:&crate::game::Piece,slot:Option<usize>|slot
        .and_then(|i|p.items.get(i)).is_some_and(|x|gear(g,6,x.id)!=0);
    let mut reserved=Vec::new();
    if lap.is_some() || core || g.round==g.d.boss_round(){
        for k in [1,2]{
            if !missing(k){continue}
            if let Some(item)=g.visible_items().find(|it|gear(g,6,it.id)==k){
                reserved.push(item.uid);
            }
        }
    }
    let mut protect=Vec::new();
    let mut deploy=Vec::new();
    if let Some((p,on))=lap{
        protect.push(p.uid);
        if core && !on {deploy.push(p.uid)}
        if core && have!=3{
            let equip=|c:&Cand|matches!(c.act,Act::Equip(i,u,slot)
                if u==p.uid && missing(visible(i)) && !keep_slot(p,slot));
            if choices.iter().any(equip){choices.retain(equip);return true}
        }
    }
    if let Some((p,on))=silver{
        protect.push(p.uid);
        if core && have==3 && !on && !g.bond_active(kj){deploy.push(p.uid)}
    }
    // Prefer existing board members, then Harmony, native Kjerag, then
    // transformed members. Duplicate base IDs never fill two positions.
    roster.retain(|(p,_)|!matches!(cname(g,p),LAP|SILVER) && (cname(g,p)=="魔王"||member(p)));
    roster.sort_by_key(|(p,on)|(!on,cname(g,p)!="魔王",!g.d.ch(p.id).bonds.contains(&kj)));
    let mut names=Vec::new();
    let need=if core && have==3 && (silver.is_none() || (g.bond_active(kj) && !silver.is_some_and(|(_,on)|on))) {2}else{1};
    for (p,on) in roster{
        let name=cname(g,p);
        if names.contains(&name){continue}
        if !core && name!="魔王" && (lap.is_none() || silver.is_none()){continue}
        names.push(name);
        protect.push(p.uid);
        if core && have==3 && !on && !g.bond_active(kj){deploy.push(p.uid)}
        if names.len()==need{break}
    }
    let allowed=|c:&Cand|match c.act{
        Act::Sell(u)=>!protect.contains(&u) && !reserved.contains(&u),
        Act::Destroy(u)=>!reserved.contains(&u),
        Act::Bench(u) if core=>!protect.contains(&u) || (have!=3 && Some(u)!=target),
        Act::Equip(i,u,slot)=>{
            if reserved.contains(&i) && Some(u)!=target{return false}
            if let Some((p,_))=lap{
                if p.uid==u && keep_slot(p,slot){return false}
            }
            if core && have==3 && protect.contains(&u) && slot.is_some(){
                if let Some(p)=g.piece(u){if member(p) && keep_slot(p,slot){return false}}
            }
            true
        }
        _=>true
    };
    if choices.iter().any(allowed){choices.retain(allowed)}
    if !core || lap.is_none(){return false}
    for uid in deploy{
        let direct=|c:&Cand|matches!(c.act,Act::Field(u) if u==uid);
        if choices.iter().any(direct){choices.retain(direct);return true}
        let open=|c:&Cand|{
            if !matches!(c.act,Act::Bench(_)) || !allowed(c){return false}
            let mut trial=g.clone();
            trial.apply_cand(&c.act) && trial.prep_field_tile(uid).is_some()
        };
        if choices.iter().any(open){choices.retain(open);return true}
    }
    if have==3 && !g.bond_active(kj) && names.len()<need{
        let fill=|c:&Cand|selectable(g,&c.act).is_some_and(|(kind,id)|{
            if kind!=Kind::Chess{return false}
            let card=g.d.ch(g.d.base_chess(id));
            let n=card.name.as_str();
            (n=="魔王" || card.bonds.contains(&kj)) && !names.contains(&n) && !(n==SILVER && silver.is_some())
        });
        if choices.iter().any(fill){choices.retain(fill);return true}
    }
    false
}
fn route_mask(g:&Game,s:&mut Pressure,choices:&mut Vec<Cand>){
    let core=Some(g.round)==g.d.hidden_round();
    let board=||g.board.v.iter().map(|(_,p)|p);
    let all=||board().chain(g.hand.iter().flatten());
    let held=|n:&str|all().any(|p|cname(g,p)==n);
    if s.course[2]=="hard"{
        if kj_mask(g,core,choices){return}
        if held("荒芜拉普兰德") {
            let needed=|k:u8|k>0 && !g.visible_items().any(|x|gear(g,6,x.id)==k)
                && !all().any(|p|cname(g,p)=="荒芜拉普兰德" && p.items.iter().any(|it|gear(g,6,it.id)==k));
            let get=|c:&Cand|selectable(g,&c.act).is_some_and(|(kind,id)|kind==Kind::Item && needed(gear(g,6,id)));
            if choices.iter().any(get){choices.retain(get);return}
        }
        for n in ["凛御银灰","耶拉","缪尔赛思","荒芜拉普兰德"]{
            if held(n)||s.visits.contains_key(&format!("buy/{n}")){continue}
            if core && n!="荒芜拉普兰德" && !held("荒芜拉普兰德"){continue}
            if n=="荒芜拉普兰德" && !held("凛御银灰") && !g.visible_items().any(|x|gear(g,6,x.id)==2){continue}
            let k=match n{"耶拉"=>2,"缪尔赛思"=>1,_=>0};
            if k!=0 && g.visible_items().chain(all().filter(|p|!core || cname(g,p)=="荒芜拉普兰德").flat_map(|p|p.items.iter())).any(|x|gear(g,6,x.id)==k){continue}
            let buy=|c:&Cand|selectable(g,&c.act).is_some_and(|(kind,id)|kind==Kind::Chess && g.d.ch(g.d.base_chess(id)).name==n);
            if choices.iter().any(buy){
                choices.retain(buy);
                s.visits.insert(format!("buy/{n}"),1);
                return
            }
        }
    }
    if core{return}
    // Only protect a shared center slot. A legal replacement may take its place.
    let need=s.attended<3;
    let reserve=||g.hand.iter().flatten();
    let helper=|n:&str|matches!(n,"华法琳"|"凛御银灰"|"阿米娅"|"Mon3tr") && s.visits.get(n).copied().unwrap_or(0)<3;
    let required=|p:&crate::game::Piece| {
        let n=cname(g,p);
        need && center(n) || helper(n)
    };
    let same=|p:&crate::game::Piece,q:&crate::game::Piece|{
        let n=cname(g,p);let m=cname(g,q); n==m || center(n)&&center(m)
    };
    let allowed=|c:&Cand|match c.act{
        Act::Sell(u)=>!all().any(|p|p.uid==u && required(p) && !all().any(|q|q.uid!=u&&same(p,q))),
        Act::Bench(u)=>!board().any(|p|p.uid==u && required(p) && !board().any(|q|p.uid!=q.uid&&same(p,q)) &&
            !(center(cname(g,p)) && reserve().any(|q|center(cname(g,q))) && s.swap_round!=g.round)),
        _=>true
    };
    for group in ["center","华法琳","凛御银灰","阿米娅","Mon3tr"]{
        let wanted=|p:&crate::game::Piece|if group=="center"{need&&center(cname(g,p))}else{helper(group)&&cname(g,p)==group};
        if board().any(wanted)||!reserve().any(wanted){continue}
        let direct=|c:&Cand|matches!(c.act,Act::Field(u) if reserve().any(|p|p.uid==u&&wanted(p)));
        if choices.iter().any(direct){choices.retain(direct);return}
        let open=|c:&Cand|{
            let Act::Bench(u)=c.act else{return false};
            if board().any(|p|p.uid==u&&required(p)){return false}
            let mut trial=g.clone();
            trial.apply_cand(&c.act)&&reserve().any(|p|wanted(p)&&trial.prep_field_tile(p.uid).is_some())
        };
        if choices.iter().any(open){choices.retain(open);return}
    }
    if choices.iter().any(allowed){choices.retain(allowed)}
}
fn combo(s:&Pressure)->bool{s.course.first().is_some_and(|v|v=="@")}
fn combo_boost(g:&Game,s:&Pressure,a:&Act)->Option<u8>{
    let board=||g.board.v.iter().map(|(_,p)|p);
    let all=||board().chain(g.hand.iter().flatten());
    let center=&s.course[2];
    let id=if s.course[1]=="arcaneShip"{3}else{4};
    let goal_on=!s.course[1].is_empty();
    let target=|name:&str|s.course[2..].iter().any(|x|x==name);
    match a{
        Act::Buy(_)|Act::Offer(_)=>{
            let (kind,item)=selectable(g,a)?;
            if kind==Kind::Chess{
                let name=g.d.ch(g.d.base_chess(item)).name.as_str();
                let held=all().filter(|p|cname(g,p)==name).any(|p|name!="华法琳" || !g.d.ch(p.id).is_golden);
                if target(name) && !held{return Some(if matches!(a,Act::Offer(_)){5}else{0})}
                if goal_on && !held && id==4 && name=="承曦格雷伊"{return Some(2)}
            }else if goal_on && kind==Kind::Item{
                let k=gear(g,id,item);
                if k>0 && !g.visible_items().any(|x|gear(g,id,x.id)==k) &&
                    !all().any(|p|cname(g,p)==center && p.items.iter().any(|x|gear(g,id,x.id)==k)){return Some(2)}
            }
        }
        Act::Field(u)=>{
            let name=cname(g,g.hand.iter().flatten().find(|p|p.uid==*u)?);
            if target(name) && !board().any(|p|cname(g,p)==name){return Some(1)}
        }
        Act::Equip(it,u,slot) if goal_on=>{
            let p=all().find(|p|p.uid==*u && cname(g,p)==center)?;
            let k=gear(g,id,g.visible_items().find(|x|x.uid==*it)?.id);
            if k!=0 && !p.items.iter().any(|x|gear(g,id,x.id)==k) && !slot.is_some_and(|j|gear(g,id,p.items[j].id)!=0){
                return Some(if p.items.iter().any(|x|gear(g,id,x.id)!=0){4}else{3})
            }
        }
        _=>{}
    }
    None
}
fn joint(g:&Game,s:&Pressure)->bool{
    s.course[2..4].iter().all(|n|g.board.v.iter().map(|(_,p)|p).chain(g.hand.iter().flatten()).any(|p|cname(g,p)==n))
}
fn mark_combo(g:&Game,s:&mut Pressure){
    let on=|n:&str|g.board.v.iter().any(|(_,p)|cname(g,p)==n);
    let prior=s.visits.get(&s.course[2]).copied().unwrap_or(0);
    let held=joint(g,s);
    let playing=s.course[2..4].iter().all(|n|on(n));
    let force=Some(g.round)!=g.d.hidden_round() && s.course[2..].iter().any(|n|s.visits.get(n).copied().unwrap_or(0)<3 && (on(n)||g.hand.iter().flatten().any(|p|cname(g,p)==n)));
    s.course_stat=json!([s.course[2],held,playing,force,prior]);
    if playing && force && s.course_round!=g.round{
        s.course_round=g.round;
        for n in &s.course[2..]{if on(n){*s.visits.entry(n.clone()).or_default()+=1}}
    }
}
fn combo_mask(g:&Game,s:&mut Pressure,choices:&mut Vec<Cand>){
    if Some(g.round)==g.d.hidden_round(){return}
    if s.course[0]=="@" && s.course_round==-1{
        s.course_round=-2;
        let legal=|name:&str|g.d.visible_chess.iter().any(|&id|{
            let c=g.d.ch(id);
            !c.is_diy && !c.is_golden && c.name==name && !g.banned_chess.contains(&id) && !g.chess_excluded(id)
        });
        if !legal("华法琳"){s.course.clear();return}
        if !legal(&s.course[2]){
            let Some(n)=["空弦","霍尔海雅","佩佩","凛御银灰"].into_iter().find(|n|legal(n)) else{s.course.clear();return};
            s.course[2]=n.to_owned();s.course[1].clear();
        }
        let mut v=s.course[..4].to_vec();
        for n in &s.course[4..]{
            if let Some(a)=[n.as_str(),"阿米娅","Mon3tr","凛御银灰"].into_iter().find(|x|legal(x)&&!v.iter().any(|y|y==x)){v.push(a.to_owned())}
        }
        s.course=v;
    }
    let pending=|n:&str|s.visits.get(n).copied().unwrap_or(0)<3;
    let all=||g.board.v.iter().map(|(_,p)|p).chain(g.hand.iter().flatten());
    let force=joint(g,s) && all().any(|p|s.course[2..].iter().any(|n|cname(g,p)==n && pending(n)));
    let protect=|n:&str|s.course[2..].iter().any(|x|x==n) && (pending(n)||force && s.course[2..4].iter().any(|x|x==n));
    let on=|n:&str|g.board.v.iter().any(|(_,p)|cname(g,p)==n);
    let allowed=|c:&Cand|match c.act{
        Act::Sell(u)=>!all().any(|p|p.uid==u && protect(cname(g,p)) &&
            (!all().any(|q|q.uid!=u && cname(g,p)==cname(g,q) && g.d.ch(q.id).is_golden) || force && on(cname(g,p)))),
        Act::Bench(u)=>!force || !g.board.v.iter().any(|(_,p)|p.uid==u && protect(cname(g,p))),
        _=>true
    };
    if force{
        for n in &s.course[2..]{
            if !protect(n)||on(n){continue}
            let ids:Vec<_>=g.hand.iter().flatten().filter(|p|cname(g,p)==n).map(|p|p.uid).collect();
            if ids.is_empty(){continue}
            let direct=|c:&Cand|matches!(c.act,Act::Field(u) if ids.contains(&u));
            if choices.iter().any(direct){choices.retain(direct);return}
            let open=|c:&Cand|{
                if !matches!(c.act,Act::Bench(_)) || !allowed(c){return false}
                let mut trial=g.clone();
                trial.apply_cand(&c.act) && ids.iter().any(|&u|trial.prep_field_tile(u).is_some())
            };
            if choices.iter().any(open){choices.retain(open);return}
        }
    }
    if choices.iter().any(allowed){choices.retain(allowed)}
}

fn course_rule(g:&Game,name:&str,n:u8)->(bool,bool){
    let support=matches!(name,"维什戴尔"|"莫菲丝"|"赤刃明霄陈");
    let core=Some(g.round)==g.d.hidden_round();
    if support {(true,core || g.round==g.d.boss_round())}
    else {let need=!core && n<3;(need,need)}
}
fn course_mask(g:&Game,s:&mut Pressure,choices:&mut Vec<Cand>){
    if s.course.is_empty(){return} if route(s){route_mask(g,s,choices);return} if combo(s){combo_mask(g,s,choices);return}
    if s.course.len()>1 {
        let diy=g.diy_stock_entries();
        let chosen=s.course.iter().find(|name| {
            diy.iter().any(|&(id,_,_)| g.d.ch(id).name==**name && !g.banned_chess.contains(&id) && !g.chess_excluded(id)) ||
            g.d.visible_chess.iter().any(|&id| {
                let c=g.d.ch(id);
                !c.is_diy && !c.is_golden && c.name==**name && !g.banned_chess.contains(&id) && !g.chess_excluded(id)
            })
        }).cloned();
        s.course=chosen.into_iter().collect();
    }
    let Some(name)=s.course.first() else{return};
    let (keep,force)=course_rule(g,name,s.attended);
    if !keep{return}
    let same=|p:&crate::game::Piece|p.kind==Kind::Chess && g.d.ch(g.d.base_chess(p.id)).name==*name;
    let gold=|p:&crate::game::Piece|g.d.ch(p.id).is_golden;
    let board:Vec<_>=g.board.v.iter().filter_map(|(_,p)|same(p).then_some(p)).collect();
    let hand:Vec<_>=g.hand.iter().flatten().filter(|p|same(p)).collect();
    if board.is_empty() && hand.is_empty(){return}
    let elites=board.iter().chain(&hand).filter(|p|gold(p)).count();
    let need=force && board.is_empty();
    let direct=|a:&Cand|matches!(a.act,Act::Field(u) if hand.iter().any(|p|p.uid==u));
    if need && choices.iter().any(direct){let prefer=hand.iter().any(|p|gold(p)) && choices.iter().any(|c|matches!(c.act,Act::Field(u) if hand.iter().any(|p|p.uid==u && gold(p)))) && s.swap_round==g.round; choices.retain(|c|direct(c) && (!prefer || matches!(c.act,Act::Field(u) if hand.iter().any(|p|p.uid==u && gold(p)))));return}
    // Only allow a withdrawal leading to an immediate legal redeployment.
    let replace=force && board.len()==1 && !gold(board[0]) && hand.iter().any(|p|gold(p));
    let can_open=|c:&Cand|{
        let Act::Bench(u)=c.act else{return false};
        if !need && !(replace && board[0].uid==u){return false}
        let mut trial=g.clone();
        trial.apply_cand(&c.act) && hand.iter().any(|p| (need || gold(p)) && trial.prep_field_tile(p.uid).is_some())
    };
    if need && choices.iter().any(can_open){choices.retain(can_open);return}
    if need && g.hand.iter().all(Option::is_some) {
        let token=|c:&Cand|matches!(c.act,Act::Field(u) if g.hand.iter().flatten().any(|p|p.uid==u && p.kind==Kind::Token));
        if choices.iter().any(token){choices.retain(token);return}
    }
    if replace && choices.iter().any(can_open){s.swap_round=g.round;}
    choices.retain(|c|match c.act {
        Act::Sell(u)=>board.iter().chain(&hand).find(|p|p.uid==u).map_or(true,|p|
            elites>usize::from(gold(p)) && !(force && board.len()==1 && board[0].uid==u)),
        Act::Bench(u) if force && board.len()==1 && board[0].uid==u=>can_open(c),
        _=>true
    });
}

pub(crate) fn training_choices(g: &mut Game, sh: &Shared, ctx: &Ctx, ex: &cands::EnumExtra) -> Vec<Cand> {
    let Some(require) = STATE.with(|s| s.borrow().as_ref().map(|p| p.require_deployment)) else {
        return g.enumerate_econ(&sh.tabs, &sh.gains, ctx, ex);
    };
    let (mut choices, blocked) = prep_choices(g, sh, ctx, ex, learned_layout(), require);
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let s = state.as_mut().unwrap();
        if blocked { s.end_blocked += 1; }
        course_mask(g,s,&mut choices);
        s.shop_audit.observe(g, &choices);
    });
    choices
}

thread_local! {
    static PLACEMENT: RefCell<Option<(crate::gen::GenRs,usize,usize)>> = RefCell::new(None);
    static SNAPSHOT: RefCell<Option<(attn::AttnNet,attn::AttnWork)>> = RefCell::new(None);
}



// Only called by Wolf6. The first eight entries are component stages.
fn helper(g:&Game,p:&crate::game::Piece)->Option<usize>{
    if p.kind!=Kind::Chess {return None}
    support_id(g,p.id)
}
fn support_id(g:&Game,id:CId)->Option<usize>{
    match g.d.ch(g.d.base_chess(id)).name.as_str(){
        "维什戴尔"=>Some(0),"莫菲丝"=>Some(1),"荒芜拉普兰德"=>Some(2),_=>None
    }
}
fn goal(id:usize)-> &'static str { if matches!(id,2|6|7) {"kjeragShip"} else if id==4 {"skillfulShip"} else {"arcaneShip"} }
fn gear(g:&Game,id:usize,it:u16)->u8{
    let r=g.d.it(it);
    if crate::jsv::truthy(r.raw.get("canGiveBond")) {1}
    else if r.give_bond.as_deref()==Some(goal(id)) {2} else {0}
}
fn guide(g:&Game)->[u8;16]{
    let mut stages=[0;16];
    for (p,on) in g.board.v.iter().map(|(_,p)|(p,true)).chain(g.hand.iter().flatten().map(|p|(p,false))){
        if p.kind!=Kind::Chess {continue}
        let j=match g.d.ch(g.d.base_chess(p.id)).name.as_str(){
            "Mon3tr"=>0,"华法琳"=>if g.d.ch(p.id).is_golden {2}else{1},
            "阿米娅"=>3,"薇薇安娜"=>4,"凛御银灰"=>5,"佩佩"=>6,"空弦"=>7,
            _=>8
        };
        if j<8 { stages[j]=stages[j].max(if on {2}else{1}); }
        for id in helper(g,p).into_iter().chain(match cname(g,p) {
            "空弦"=>vec![3,4,6],"霍尔海雅"=>vec![5],"佩佩"=>vec![7],_=>vec![]
        }){
            let id0=id;
            let id=if id==5 {4}else{id};
            let bits=p.items.iter().fold(0,|a,x|a|gear(g,id,x.id));
            let mut stage=if bits==0 {1}else{2};
            if bits==3 {
                let items:Vec<_>=p.items.iter().map(|x|x.id).collect();
                for b in crate::bonds::granted_bonds_by_morph(g.d,&items){
                    if g.d.bond(b).id==goal(id){
                        stage=if on && g.bonds[b as usize].as_ref().is_some_and(|v|v.active){4}else{3};
                    }
                }
            }
            stages[8+id0]=stages[8+id0].max(stage);
        }
    }
    stages
}
fn selectable(g:&Game,a:&Act)->Option<(Kind,u16)>{
    match a {
        Act::Buy(j)=>g.shop.slots.get(*j)?.as_ref().map(|c|(c.kind,c.id)),
        Act::Offer(j)=>g.offers.first()?.slots.get(*j).map(|c|(c.kind,c.id)),
        _=>None
    }
}
// 0 buy, 1 field, 2 buy gear, 3 first gear, 4 second gear, 5/6 offer operator/gear.
fn boost(g:&Game,act:&Act)->Option<(usize,u8)>{
    let board=||g.board.v.iter().map(|(_,p)|p);
    let all=||board().chain(g.hand.iter().flatten());
    match act {
        Act::Buy(_)|Act::Offer(_)=>{
            let offer=matches!(act,Act::Offer(_));
            let (kind,item)=selectable(g,act)?;
            if kind==Kind::Chess{
                let id=support_id(g,item)?;
                if !all().any(|p|helper(g,p)==Some(id)){return Some((id,if offer {5}else{0}))}
            } else if kind==Kind::Item {
                for p in all(){
                    let Some(id)=helper(g,p) else {continue};
                    let k=gear(g,id,item);
                    if k!=0 && !p.items.iter().chain(g.visible_items()).any(|x|gear(g,id,x.id)==k){
                        return Some((id,if offer {6}else{2}))
                    }
                }
            }
        },
        Act::Field(uid)=>{
            let id=helper(g,g.hand.iter().flatten().find(|p|p.uid==*uid)?)?;
            if !board().any(|p|helper(g,p)==Some(id)){return Some((id,1))}
        },
        Act::Equip(it,uid,slot)=>{
            let p=all().find(|p|p.uid==*uid)?;
            let id=helper(g,p)?;
            let k=gear(g,id,g.visible_items().find(|x|x.uid==*it)?.id);
            if k!=0 && !p.items.iter().any(|x|gear(g,id,x.id)==k)
                && !slot.is_some_and(|j|gear(g,id,p.items[j].id)!=0){
                let second=p.items.iter().any(|x|gear(g,id,x.id)!=0);
                return Some((id,if second {4}else{3}))
            }
        },_=>{}
    }
    None
}
pub fn choose(g: &mut Game, sh: &Shared, ctx: &Ctx, st: &St, phase: &str, cands: &[Cand], last: Option<&ScoreOut>) -> usize {
    if !cands.is_empty() { capture_operation_start(g); mu_check(g,true); }
    let (train, parity) = STATE.with(|s| {
        let s = s.borrow();
        let s = s.as_ref().unwrap();
        (s.train, s.parity)
    });
    if cands.is_empty() || (!train && cands.len() == 1) { return 0; }
    let score = last.map(|s| (s.total, s.dmg, s.surv, s.pen));
    let tk = g.tokens(&sh.tabs, ctx, st, phase, score, cands);
    let native = if !train || parity {
        let (scores, value) = attn::forward_toks(sh.attn.as_ref().expect("Alpha Ark weights"),
            &mut attn::AttnWork::default(), &tk, cands);
        Some((scores, value))
    } else { None };
    if !train {
        let scores = &native.as_ref().unwrap().0;
        return (1..scores.len()).fold(0, |a, i| if scores[i] > scores[a] { i } else { a });
    }
    let mut packet = policy_observation(g, sh, &tk, cands);
    // Training-only metadata, outside the observation and exported weights.
    let level = if phase == "econ" && g.round < g.d.boss_round()
        && Some(g.round) != g.d.hidden_round() && g.shop.upgrade_price > 0.0 {
        STATE.with(|s| s.borrow().as_ref().and_then(|p| p.level_bias))
            .and_then(|b| cands.iter().position(|c| matches!(c.act, Act::Level)).map(|i| (i,b)))
    } else { None };

    if let Some((i,_)) = level { packet["paidLevelIndex"] = json!(i); }
    let (courtyard_bias, mult) = STATE.with(|s| {let st=s.borrow(); let v=st.as_ref().unwrap(); (v.courtyard_bias,v.support_mult)});
    let mut support = Vec::new();
    if mult > 0 {
        packet["guide"] = json!(guide(g));
        if matches!(phase,"econ"|"offer") {
            for (i,c) in cands.iter().enumerate() {
                if let Some((id,kind))=STATE.with(|cell|{
                    let st=cell.borrow();
                    let s=st.as_ref().unwrap();
                    if route(s) && mult>1 {
                        if let Some(k)=route_weight(g,s,&c.act){
                            if let Some((Kind::Chess,card))=selectable(g,&c.act){
                                if g.d.ch(g.d.base_chess(card)).name=="缪尔赛思" {
                                    return Some((6,if matches!(c.act,Act::Offer(_)){6}else{2}))
                                }
                            }
                            return Some((5,k))
                        }
                    }
                    if let Some((Kind::Chess,card))=selectable(g,&c.act){
                        if g.d.ch(g.d.base_chess(card)).name=="缪尔赛思" {
                            return Some((4,if matches!(c.act,Act::Offer(_)){6}else{2}))
                        }
                    }
                    if combo(s) && Some(g.round)!=g.d.hidden_round(){
                        if let Some(k)=combo_boost(g,s,&c.act){return Some((3,k))}
                        if s.course[1]=="arcaneShip" && matches!(c.act,Act::Equip(..)) && boost(g,&c.act).is_some_and(|(j,_)|j<2){return None}
                    }
                    boost(g,&c.act)
                }) {
                    let factor = if id==6 {20}else if id==5 {kind}else{match (mult,kind) {
                        (1,_)=>1,(10,2|6)=>3,(50,2|6)=>8,
                        (10,1|3)=>5,(50,1|3)=>20,_=>mult
                    }};
                    support.push((i,(factor as f32).ln(),id,kind));
                }
            }
            if !support.is_empty() { packet["support"] = json!(support); }
        }
    }
    let mut courtyard = Vec::new();
    if courtyard_bias > 0. && !STATE.with(|c|{let st=c.borrow();let s=st.as_ref().unwrap();combo(s)||route(s)}) && matches!(phase,"econ"|"offer") && Some(g.round) != g.d.hidden_round() {
        STATE.with(|s| {
            let state = s.borrow();
            let _ = state;
            for (i, candidate) in cands.iter().enumerate() {
                if let Act::Field(uid) = &candidate.act {
                    // Only already legal operator actions. Never boost reserve summons or duplicates.
                    if let Some(p) = g.hand.iter().flatten().find(|p| p.uid == *uid && p.kind == Kind::Chess) {
                        let id = g.d.base_chess(p.id);
                        if matches!(g.d.ch(id).name.as_str(), "Mon3tr" | "凛御银灰" | "阿米娅")
                            && !g.board.v.iter().any(|(_,x)| x.kind == Kind::Chess && g.d.base_chess(x.id) == id) {
                            courtyard.push(i);
                        }
                    }
                    continue;
                }
                let Some((Kind::Chess,card))=selectable(g,&candidate.act) else {continue};
                let id = g.d.base_chess(card);
                if !matches!(g.d.ch(id).name.as_str(),
                    "Mon3tr" | "凛御银灰" | "阿米娅" | "佩佩") { continue; }
                if !g.board.v.iter().map(|(_,p)| p).chain(g.hand.iter().flatten())
                    .any(|p| p.kind == Kind::Chess && g.d.base_chess(p.id) == id) {
                    courtyard.push(i);
                }
            }
        });
        if !courtyard.is_empty() { packet["courtyardIndices"] = json!(courtyard); }
    }
    if STATE.with(|s| s.borrow().as_ref().unwrap().native_rng.is_some()) {
        let start=std::time::Instant::now();
        return SNAPSHOT.with(|cell| {
            let mut snapshot=cell.borrow_mut();
            let (net,work)=snapshot.as_mut().expect("missing training snapshot");
            work.wolf_actions=serde_json::from_value(packet["actions"].clone()).unwrap();
            let (mut logits,_)=attn::forward_toks(net,work,&tk,cands);
            if let Some((i,bias)) = level {
                let top = logits.iter().copied().fold(f32::NEG_INFINITY,f32::max) as f64;
                let denom: f64 = logits.iter().map(|&x| (x as f64-top).exp()).sum();
                packet["rawLevelProb"] = json!((logits[i] as f64-top).exp()/denom);
                logits[i] += bias;
            }
            for &i in &courtyard { logits[i] += courtyard_bias; }
            for &(i,b,_,_) in &support { logits[i]+=b; }
            let max=logits.iter().copied().fold(f32::NEG_INFINITY,f32::max) as f64;
            let weights:Vec<f64>=logits.iter().map(|x|(*x as f64-max).exp()).collect();
            let z=weights.iter().sum::<f64>();
            assert!(z.is_finite() && z>=1. && work.wolf_values.iter().all(|x|x.is_finite()));
            STATE.with(|s| {
                let mut guard=s.borrow_mut();
                let p=guard.as_mut().unwrap();
                let mut u=p.native_rng.as_mut().unwrap().next()*z;
                let idx=weights.iter().position(|w|{u-=w; u<0.}).unwrap_or(weights.len()-1);
                let logp=logits[idx] as f64-max-z.ln();
                p.native_rows.push(serde_json::to_string(&(packet,g.round,idx,logp,json!(work.wolf_values))).unwrap());
                p.native_seconds+=start.elapsed().as_secs_f64();
                idx
            })
        });
    }
    packet["event"] = json!("policy");
    packet["round"] = json!(g.round);
    packet["phase"] = json!(phase);
    packet["native"] = json!(native);
    let reply = ask(packet);
    let index = reply["action"].as_u64().expect("missing action") as usize;
    assert!(index < cands.len(), "illegal policy index");
    index
}

pub fn layout(g: &mut Game) {
    if let Some(plans) = wolf_teacher::layouts(g) {
        STATE.with(|s| {
            if let Some(p) = s.borrow_mut().as_mut() { p.layout_candidates = plans.len(); }
        });
        if let Some((plan, _)) = plans.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            teach::apply_plan(g, &teach::plan_out(plan), 3);
        }
    }
}

pub(crate) fn joint_enabled() -> bool {
    STATE.with(|s| s.borrow().as_ref().is_some_and(|p| p.joint_layout))
}

pub(crate) fn learned_layout() -> bool {
    STATE.with(|s| s.borrow().as_ref().is_some_and(|p| p.learn_summons))
}

fn apply_joint_plan(g: &mut Game, plan: &Value) -> bool {
    if plan.is_array() { return teach::apply_plan(g, plan, 8); }
    // Keep non-recallable tokens separate while resolving the final owner geometry.
    // They can stay exactly where they were, or be lifted into overflow, never dragged.
    let locked: Vec<_> = fixed_summons(g).into_iter().map(|k| (k,g.board.delete(k).unwrap())).collect();
    if !g.recall_layout_tokens() || !teach::apply_plan(g, &plan["operators"], 8) { return false; }
    for (k, token) in locked {
        if g.board.has(k) { return false; }
        if g.legal(&token,k.0,k.1,None) { g.board.set(k,token); }
        else { g.stow(token,true,None); }
    }
    g.recompute();
    for entry in plan["summons"].as_array().into_iter().flatten() {
        let (Some(owner), Some(id), Some(tile), Some(direction)) = (entry[0].as_u64(), entry[1].as_u64(), entry[2].as_str(), entry[3].as_str()) else { return false; };
        let Some((r,c)) = tile.split_once(',').and_then(|(r,c)| Some((r.parse::<i32>().ok()?,c.parse::<i32>().ok()?))) else { return false; };
        let Some(dir) = crate::game::Dir::parse(direction) else { return false; };
        if let Some(p) = g.board.get((r,c)) {
            if p.kind == Kind::Token && p.owner_uid == Some(owner as u32) && p.id == id as u16
                && p.dir.unwrap_or(crate::game::Dir::Right) == dir { continue; }
            return false;
        }
        let uid = g.hand.iter().flatten().find(|p| p.kind == Kind::Token && p.owner_uid == Some(owner as u32) && p.id == id as u16).map(|p| p.uid);
        let Some(uid) = uid else { return false; };
        if g.move_to_board(uid, r, c, dir).is_err() { return false; }
    }
    plan["summons"].as_array().into_iter().flatten().all(|entry| {
        let owner = entry[0].as_u64().unwrap() as u32;
        let id = entry[1].as_u64().unwrap() as u16;
        g.board.v.iter().any(|(k,p)| p.kind == Kind::Token && p.owner_uid == Some(owner) && p.id == id
            && crate::game::key_str(*k) == entry[2].as_str().unwrap()
            && p.dir.unwrap_or(crate::game::Dir::Right) == crate::game::Dir::parse(entry[3].as_str().unwrap()).unwrap())
    })
}

fn reply_plan(gm: &crate::gen::GenRs, state: &Value, reply: &Value) -> Option<Value> {
    let tiles = serde_json::from_value::<Vec<i32>>(reply["tiles"].clone()).ok()?;
    let dirs = serde_json::from_value::<Vec<i32>>(reply["dirs"].clone()).ok()?;
    gm.joint_plan(state, &tiles, &dirs)
}

pub(crate) fn joint_layout(g: &mut Game, sim: &SimCtx, team_lp: f64) {
    let hidden = Some(g.round) == g.d.hidden_round();
    let boss = hidden || g.round == g.d.boss_round();
    let mut wave = if boss {
        let id = if hidden { &g.setup.hidden_boss_id } else { &g.boss_id };
        teach::boss_wave(g.d, &g.setup, g.round, id.as_deref().unwrap_or_default())
    } else { teach::normal_wave(g.d, &g.setup, g.round) };
    if learned_layout() {
        wave.spawns = if boss { teach::boss_field_spawns(g.d,g.round,&wave,&g.bounties,"ai_0") }
            else { teach::with_bounties(g.d,g.round,&wave,&g.bounties,"ai_0") };
    }
    let mut state = encoded_joint_state(g, &wave, boss, learned_layout());
    if training_life().is_some() { state["lp"] = json!(policy_life(g)); }
    let available_summons = state["pieces"].as_array().map_or(0, |p| p.iter().filter(|x| x.get("wolfToken").is_some()).count());
    let gm = crate::gen::rs().expect("missing placement feature tables");
    let mut applied = false;
    if let Ok(features) = gm.joint_features(&state) {
        let fraction = STATE.with(|s| { let p = s.borrow(); let p = p.as_ref().unwrap();
            if boss { p.local_boss_fraction }
            else if p.focus_layout && g.board.v.iter().any(|(_,x)| x.kind==Kind::Chess &&
                matches!(g.d.ch(g.d.base_chess(x.id)).name.as_str(),
                "Mon3tr"|"阿米娅"|"凛御银灰"|"维什戴尔"|"莫菲丝"|"荒芜拉普兰德") || (route(p) && x.kind==Kind::Chess && matches!(cname(g,x),"佩佩"|"霍尔海雅"|"华法琳"))) { 1.0 }
            else { p.local_normal_fraction } });
        let local = (derive_seed(g.seed, &format!("wolf-local-layout:{}", g.round)) as f64 / 4294967296.0) < fraction;
        let native=crate::gen::gpu_layout(&features,derive_seed(g.seed,&format!("test-layout-{}",g.round)),local).or_else(||PLACEMENT.with(|v| {
            let snapshot=v.borrow();
            let (net,width,count)=snapshot.as_ref()?;
            let start=std::time::Instant::now();
            let mut result=net.wolf_search(&state,&features,derive_seed(g.seed,&format!("test-layout-{}",g.round)),
                *width,if local{*count}else{0});
            result["seconds"]=json!(start.elapsed().as_secs_f64());
            Some(result)
        }));
        let reply = ask(json!({"event":"layout","round":g.round,"nativeLayout":native,"features":features,"local":local,
            "phase":if hidden {"hidden"} else if boss {"boss"} else {"normal"}}));
        // This snapshot is taken before the main action changes the live board.
        let original = if local { Some(g.clone()) } else { None };
        if let Some(plan) = reply_plan(gm, &state, &reply) {
            let mut shadow = g.clone();
            if apply_joint_plan(&mut shadow, &plan) {
                *g = shadow;
                applied = true;
            }
        }
        let mut evaluated = Vec::new();
        if let Some(original) = original {
            for (index, candidate) in reply["candidates"].as_array().into_iter().flatten().enumerate() {
                if let Some(plan) = reply_plan(gm, &state, candidate) {
                    if let Some(result) = local_rehearse(&original, sim, team_lp, &plan) {
                        evaluated.push(json!({"index":index,"result":result}));
                    }
                }
            }
            STATE.with(|s| { let mut state = s.borrow_mut(); let p = state.as_mut().unwrap();
                p.local_groups = usize::from(evaluated.len() >= 2);
                p.local_valid = evaluated.len();
                p.local_failed = reply["candidates"].as_array().map_or(0, |a| a.len()) - evaluated.len();
            });
        }
        send(&json!({"event":"layout_result","round":g.round,"applied":applied,"local":evaluated}));
    }
    let before = g.board.v.iter().filter(|(_, p)| p.kind == Kind::Token).count();
    if !learned_layout() || !applied { g.place_summons(); }
    let after = g.board.v.iter().filter(|(_, p)| p.kind == Kind::Token).count();
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let p = state.as_mut().unwrap();
        p.layout_candidates = usize::from(applied);
        p.layout_fallback = !applied && g.deploy_count() > 0;
        p.auto_summons = after.saturating_sub(before);
        p.learned_summons = if p.learn_summons && applied { after } else { 0 };
        p.available_summons = available_summons;
    });
}

/// Each counterfactual is a fresh copy of the exact main-line preparation state.
/// Its settlement, rescue counters and possible panics never alter the live game.
fn local_rehearse(original: &Game, sim: &SimCtx, team_lp: f64, plan: &Value) -> Option<Value> {
    let saved = STATE.with(|s| s.borrow_mut().take()).expect("pressure state");
    let copies = saved.rescue_wave_copies;
    STATE.with(|s| *s.borrow_mut() = Some(Pressure { joint_layout: true, curriculum_life: saved.curriculum_life, rescue_wave_copies: copies, ..Default::default() }));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut g = original.clone();
        let baseline = crate::training_bridge::round_start(&g).layers;
        if !apply_joint_plan(&mut g, plan) { return None; }
        if plan.is_array() { g.place_summons(); }
        g.prepare_layout_rehearsal();
        let active_at_battle: Vec<_> = g.bonds.iter().enumerate()
            .filter(|(_, b)| b.as_ref().is_some_and(|s| s.active))
            .map(|(i, _)| &g.d.bond(i as u8).id).collect();
        let hidden = Some(g.round) == g.d.hidden_round();
        let boss = hidden || g.round == g.d.boss_round();
        let before_life = g.lp;
        let geometry=if !hidden && aligned_center(&g){center_geometry(&g)}else{Value::Null};
        let (won, damage, speed, entered, after_life) = if boss {
            if !hidden { g.hidden_layer_sum = g.bonds.iter().flatten().filter(|b| b.active).map(|b| b.layers).sum(); }
            let mut life = if hidden { team_lp } else { leader_life(g.lp.max(0.0)) };
            g.phase = if hidden { Phase::HiddenCore } else { Phase::FinalAssault };
            let out = teach::run_final(&mut g, sim, hidden, &mut life);
            let damage = ((out.pool.1 - out.pool.0) / out.pool.1.max(1.0)).clamp(0.0, 1.0);
            let speed = if out.victory && out.lt > 0.0 { (1.0 - out.elapsed_real / out.lt).clamp(0.0,1.0) } else { 0.0 };
            let entered = teach::finish_final(&mut g, sim, hidden, &out, life);
            (out.victory, damage, speed, entered, life)
        } else {
            g.phase = Phase::Combat;
            let pp = teach::run_normal_live(&mut g, sim);
            let rescue = prepare_rescue(&g, &pp);
            g.phase = Phase::Settle;
            teach::settle_normal(&mut g, &pp);
            if let Some(shadow) = rescue.filter(|shadow| g.alive && g.lp >= shadow.lp) { stress(shadow, sim, &pp); }
            (g.alive, 0.0, 0.0, false, g.lp)
        };
        if (!boss && won) || (!hidden && entered) { g.preview_position_layers(); }
        let after = crate::training_bridge::round_start(&g).layers;
        let delta = |key: &str| after[key].as_f64().unwrap_or(0.0) - baseline[key].as_f64().unwrap_or(0.0);
        let available = g.d.hidden_round().is_some() && g.d.config["hiddenCore"]["difficulties"].as_array()
            .is_some_and(|a| a.contains(&g.d.mode["difficulty"]));
        let mut trial=json!({"phase":if hidden {"hidden"} else if boss {"boss"} else {"normal"},"round":g.round,
            "bossRound":g.d.boss_round(),"initialLife":if boss { g.d.start_lp(env::DEFAULT_BAND) } else { initial_life(g.d.start_lp(env::DEFAULT_BAND)) },"lifeBefore":before_life,
            "lifeAfter":after_life,"battleDelta":delta("battle"),"economyDelta":delta("economy"),
            "beforePermanent":baseline["permanent"],"afterPermanent":after["permanent"],"activeAtBattle":active_at_battle,
            "won":won,"damageFraction":damage,"remainingTimeFraction":speed,"enteredCore":entered,"coreAvailable":available});
        if !geometry.is_null(){
            trial["geometry"]=geometry;
            trial["centerGains"]=crate::wolf_battle::LAST.with(|v|v.take());
        }
        Some(trial)
    }));
    let local = STATE.with(|s| s.borrow_mut().replace(saved)).expect("local state");
    match outcome {
        Ok(Some(mut result)) => {
            result["rescueAdded"] = json!(local.added);
            result["rescueCleared"] = json!(local.cleared);
            Some(result)
        }
        Ok(None) => None,
        Err(err) => { eprintln!("local layout rehearsal failed: seed {} round {}", original.seed, original.round); std::panic::resume_unwind(err) }
    }
}

/// Exercise every placeable token from the loaded game table, in both normal
/// and elite owner forms, with the same deployment and combat paths as training.
fn audit_summons(sh: &Shared, seed: u32, roster: &Value) -> Value {
    let d = &sh.d;
    let sim = env::sim_ctx();
    let mut results = Vec::new();
    let mut cases = Vec::new();
    if let Some(ids) = roster.as_array() {
        for id in ids {
            let base = d.cid(id.as_str().unwrap()).expect("unknown preset");
            for c in [base, d.ch_raw(base).golden.unwrap()] { cases.push((c,None)); }
        }
        for (ti, t) in sh.diy.unwrap().tiers.iter().enumerate() {
            if !crate::diy::tier_on(t.tier) { continue; }
            for (ci, pick) in t.cands.iter().enumerate() {
                let base = t.slots[0];
                for c in [base,d.ch_raw(base).golden.unwrap()] {
                    cases.push((c,Some((ti,ci,pick.char_id.clone()))));
                }
            }
        }
    } else {
        cases.extend((0..d.chess.len() as CId).map(|c| (c,None)));
    }
    for (c, custom) in cases {
        let tokens = d.econ().placeable_tokens(c);
        if tokens.is_empty() && !roster.is_array() { continue; }
        let expected = tokens.iter().map(|(_, n)| *n as usize).sum::<usize>();
        let front_support = tokens.iter().any(|(id, _)| matches!(d.token_ids[*id as usize].as_str(),
            "token_10041_cathy_catsld" | "token_10018_robrta_mach"));
        for boss in [false, true] {
            let _view = crate::diy::ViewGuard::new();
            let round = if boss { d.boss_round() } else { 6.min(d.boss_round() - 1) };
            STATE.with(|s| *s.borrow_mut() = Some(Pressure { joint_layout: true, rescue_wave_copies: 1, ..Default::default() }));
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut g = Game::new(d, seed);
                g.round = round;
                g.phase = Phase::Prep;
                g.band_id = Some(env::DEFAULT_BAND.into());
                g.lp = d.start_lp(env::DEFAULT_BAND) as f64;
                g.shop.level = 6;
                if boss {
                    g.boss_wave = Some(crate::waves::build_boss_wave(d, &g.setup, round, g.boss_id.as_deref().unwrap_or(""), true));
                } else { g.wave = Some(crate::waves::build_normal_wave(d, &g.setup, round)); }
                if let Some((ti,ci,_)) = &custom {
                    let tab = sh.diy.unwrap();
                    let tier = tab.tiers[*ti].tier;
                    let base = tab.tiers[*ti].slots[0];
                    let pick = crate::diy::DiyPick {base, golden:d.ch_raw(base).golden.unwrap(),tier,ti:*ti,ci:*ci,si:0};
                    g.diy_apply(&crate::diy::BringSt {tier,picks:vec![pick],used_owned:vec![],off:g.diy_off(),tab});
                }
                let owner = g.new_piece(Kind::Chess, c);
                let owner_uid = owner.uid;
                assert!(g.stow(owner, true, None).is_some(), "audit owner stow");
                let mut best = None;
                let mut deployed = 0;
                'positions: for (tile, _) in g.deploy_map_now() {
                    for dir in [crate::game::Dir::Right, crate::game::Dir::Up, crate::game::Dir::Down, crate::game::Dir::Left] {
                        let mut trial = g.clone();
                        if trial.move_to_board(owner_uid, tile.0, tile.1, dir).is_err() { continue; }
                        // Support devices need actual allies to face. Fill a few separated
                        // legal tiles with ordinary blockers so all copies can be exercised.
                        if front_support {
                            let ally = (0..d.chess.len() as CId).find(|&id| crate::bot::is_blocker(d,id)
                                && !d.ch(id).is_golden && d.econ().placeable_tokens(id).is_empty()).unwrap();
                            for _ in 0..expected {
                                let buddy = trial.new_piece(Kind::Chess, ally);
                                let uid = buddy.uid;
                                if trial.stow(buddy, true, None).is_none() { break; }
                                let mut spots: Vec<Key> = trial.deploy_map_now().into_iter().filter(|(k,_)| !trial.board.has(*k)).map(|(k,_)| k).collect();
                                spots.sort_by_key(|k| std::cmp::Reverse(trial.board.v.iter().map(|(t,_)| (k.0-t.0).abs()+(k.1-t.1).abs()).min().unwrap_or(0)));
                                if !spots.into_iter().any(|k| trial.move_to_board(uid,k.0,k.1,crate::game::Dir::Right).is_ok()) { break; }
                            }
                        }
                        trial.place_summons();
                        let count = trial.board.v.iter().filter(|(_, p)| p.kind == Kind::Token).count();
                        if best.is_none() || count > deployed { best = Some(trial); deployed = count; }
                        if deployed >= expected { break 'positions; }
                    }
                }
                let mut g = best.expect("no legal owner tile in audit");
                assert!(expected == 0 || deployed > 0, "no legal summon tile in audit");
                if front_support {
                    let mut faced = std::collections::HashSet::new();
                    for (k,p) in g.board.v.iter().filter(|(_,p)| p.kind == Kind::Token) {
                        let (r,c) = crate::game::rotate_offset(0,1,p.dir.unwrap_or(crate::game::Dir::Right));
                        let target = (k.0+r,k.1+c);
                        assert!(g.board.get(target).is_some_and(|q| q.kind == Kind::Chess) && faced.insert(target), "invalid support device target");
                    }
                }
                if boss {
                    let mut life = g.lp;
                    let out = teach::run_final(&mut g, &sim, false, &mut life);
                    json!({"deployed":deployed,"ticks":out.ticks,"bossDamage":out.pool.1-out.pool.0})
                } else {
                    let pp = teach::run_normal_live(&mut g, &sim);
                    stress(g, &sim, &pp);
                    json!({"deployed":deployed,"killed":pp["killed"]})
                }
            }));
            let state = STATE.with(|s| s.borrow_mut().take().unwrap());
            let (success, result) = match outcome {
                Ok(v) => (true, v),
                Err(e) => (false, json!({"error":e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|x| x.to_string())).unwrap_or_default()})),
            };
            results.push(json!({"owner":d.ch_raw(c).id,"custom":custom.as_ref().map(|x| &x.2),"tokens":tokens.iter().map(|(t,n)| json!([d.token_ids[*t as usize],n])).collect::<Vec<_>>(),
                "phase":if boss {"boss"} else {"normal+unite"},"success":success,"expected":expected,
                "rescueAdded":state.added,
                "rescueSpawned":state.spawned,"rescueCleared":state.cleared,"result":result}));
        }
    }
    json!({"event":"summon_audit","results":results})
}

pub fn layout_diagnosis_enabled(g: &Game) -> bool {
    STATE.with(|s| {
        s.borrow().as_ref().is_some_and(|p| {
            (p.diagnose_leader && g.round == g.d.boss_round())
                || (p.diagnose_core && Some(g.round) == g.d.hidden_round())
        })
    })
}

fn current_chess_layout(g: &Game) -> teach::Plan {
    g.board.v.iter().filter(|(_, p)| p.kind == Kind::Chess)
        .map(|(tile, p)| (p.uid, *tile, p.dir.unwrap_or(crate::game::Dir::Right))).collect()
}

/// Rehearse every legal, unique proposal on a separate copy of the same preparation state.
pub fn diagnose_layout(g: &mut Game, sim: &SimCtx, team_lp: f64) {
    let hidden = Some(g.round) == g.d.hidden_round();
    let plans = wolf_teacher::layouts(g).unwrap_or_default();
    let generated = plans.len();
    let selected = plans.iter().enumerate().max_by(|a, b| a.1.1.total_cmp(&b.1.1)).map(|(i, _)| i);
    let fallback = current_chess_layout(g);
    let candidates: Vec<(&teach::Plan, Option<f32>)> = if plans.is_empty() {
        vec![(&fallback, None)]
    } else { plans.iter().map(|(plan, score)| (plan, Some(*score))).collect() };
    let mut results = Vec::with_capacity(candidates.len());
    for (index, (plan, score)) in candidates.iter().enumerate() {
        let mut shadow = g.clone();
        let applied = teach::apply_plan(&mut shadow, &teach::plan_out(plan), 3);
        if !applied {
            // Preserve the intended legal layout even if the live swap routine cannot realize it.
            shadow = g.clone();
            let mut board = teach::plan_board(&shadow, plan);
            for (tile, piece) in &shadow.board.v {
                if piece.kind != Kind::Chess { board.set(*tile, piece.clone()); }
            }
            shadow.board = board;
            shadow.recompute();
        }
        shadow.prepare_layout_rehearsal();
        if !hidden { shadow.hidden_layer_sum = shadow.bonds.iter().flatten().filter(|s| s.active).map(|s| s.layers).sum(); }
        let mut life = if hidden { team_lp } else { shadow.lp.max(0.0) };
        shadow.phase = if hidden { Phase::HiddenCore } else { Phase::FinalAssault };
        let outcome = teach::run_final(&mut shadow, sim, hidden, &mut life);
        let seconds = outcome.elapsed_real;
        let (hp, max_hp) = outcome.pool;
        let damage = (max_hp - hp).clamp(0.0, max_hp);
        let fraction = if max_hp > 0.0 { damage / max_hp } else { 0.0 };
        results.push(json!({"index":index,"score":score,"plan":teach::plan_out(plan),
            "appliedWithGameMoves":applied,"battleSeed":outcome.bseed,
            "won":outcome.victory,"damageHp":damage,"poolMaxHp":max_hp,
            "damageFraction":fraction,"battleSeconds":seconds,"countdownSeconds":outcome.lt,"remainingLife":life}));
    }
    if let Some(i) = selected {
        // The live trajectory always uses the normal scorer's choice.
        teach::apply_plan(g, &teach::plan_out(&plans[i].0), 3);
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let p = s.as_mut().unwrap();
        p.layout_candidates = generated;
        p.layout_diagnoses.push(json!({"round":g.round,"phase":if hidden {"hidden"} else {"boss"},
            "generatedCandidates":generated,"selectedIndex":selected.unwrap_or(0),"candidates":results}));
    });
}

pub fn round_start(g: &mut Game) {
    if g.round == g.d.boss_round() { g.lp = leader_life(g.lp); }
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let Some(s) = state.as_mut() else { return; };
        s.added = 0; s.mu_step=0; s.mu_pending.clear(); s.mu_hits.clear(); s.mu_count=0;
        s.cleared = 0;
        s.spawned = 0;
        s.last_spawn = 0.0;
        s.operation_start_layers = None;
        s.paid = 0;
        s.field_actions = 0;
        s.purchases.clear();
        s.shop_audit = ShopAudit::default();
        s.elites.clear(); s.owned.clear();
        s.roster = Value::Null;
        s.reserve_deploys = 0;
        s.end_blocked = 0;
        s.vacancies = 0;
        s.bench = 0;
        s.layout_candidates = 0;
        s.local_groups = 0;
        s.local_valid = 0;
        s.local_failed = 0;
        s.layout_fallback = false;
        s.auto_summons = 0;
        s.learned_summons = 0;
        s.available_summons = 0;
        s.teammate_minor_only_cards = 0;
        if !s.copies { return; }
        if s.teammates.is_empty() {
            s.teammates = (0..3).map(|seat| VirtualTeammate::new(g, seat)).collect();
        }
        let mut rng = Rng::new(derive_seed(g.seed, &format!("pressure-pool:{}", g.round)));
        let mut order = [0, 1, 2, 3]; // 3 is the learning seat.
        rng.shuffle(&mut order);
        let player = order.iter().position(|&seat| seat == 3).unwrap();
        for &seat in &order[..player] {
            s.teammates[seat].operate(g.d, &mut g.pool, g.round);
        }
        s.teammates_after_prep = order[player + 1..].to_vec();
    });
}

fn capture_operation_start(g: &Game) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        if let Some(p) = state.as_mut() {
            if p.operation_start_layers.is_none() {
                p.operation_start_layers = Some(crate::training_bridge::round_start(g).layers);
            }
        }
    });
}

pub fn carry_unite_state(input: &mut Value, result: &Value) {
    input["tempLayers"] = result["tempLayerGains"].clone();
    if let Some(bonds) = input["bonds"].as_object_mut() {
        for (id, state) in bonds {
            if let Some(gain) = result["layerGains"][id.as_str()].as_f64() {
                state["layers"] = json!(state["layers"].as_f64().unwrap_or(0.0) + gain);
            }
        }
    }
    let Some(ends) = result["unitsEnd"].as_array() else { return; };
    let Some(units) = input["units"].as_array_mut() else { return; };
    for unit in units {
        let Some(end) = ends.iter().find(|end| end["uid"] == unit["uid"]) else { continue; };
        unit["carryState"] = match (unit["kind"].as_str(), end["alive"] == true) {
            (Some("token"), true) => json!({"sp":end["sp"]}),
            (Some("chess"), true) => json!({"sp":end["sp"],"hpPct":end["hpPct"]}),
            (Some("chess"), false) => json!({"down":true}),
            _ => Value::Null,
        };
    }
}

pub fn unite_spawns(d: &crate::data::Data, template: &Value, enemies: &[Value]) -> Vec<Value> {
    let slots = &d.file("factions").expect("missing faction slots")["templateSlots"];
    let routes = template["routes"].as_array().expect("missing unite routes");
    let actions = template["spawns"].as_array().expect("missing unite spawn actions");
    struct Group<'a> {
        host: usize,
        fly: bool,
        owners: Vec<(&'a str, Vec<&'a Value>)>,
    }
    let mut groups: Vec<Group<'_>> = Vec::new();
    for enemy in enemies {
        let Some(key) = enemy["enemyKey"].as_str() else { continue; };
        let Some(record) = crate::waves::enemy(d, key) else { continue; };
        let fly = crate::waves::is_fly_key(d, key);
        let token = enemy["isToken"] == true || record["tokenOnly"] == true;
        let slot = match (fly, token) { (true, true) => "TF", (false, true) => "T",
            (true, false) => "NF", (false, false) => "N" };
        let want = slots[slot].as_str();
        let host = actions.iter().position(|s| s.is_object()
            && s["action"].as_str().map_or(true, |a| a.is_empty() || a.eq_ignore_ascii_case("spawn"))
            && want.is_some() && s["key"].as_str().or(s["enemyKey"].as_str()) == want).unwrap_or(0);
        let i = groups.iter().position(|g| g.host == host).unwrap_or_else(|| {
            groups.push(Group {host, fly, owners: Vec::new()});
            groups.len() - 1
        });
        let owner = enemy["sourcePlayerId"].as_str().unwrap_or("");
        let owners = &mut groups[i].owners;
        if let Some((_, entries)) = owners.iter_mut().find(|(id, _)| *id == owner) {
            entries.push(enemy);
        } else {
            owners.push((owner, vec![enemy]));
        }
    }
    let mut spawns = Vec::with_capacity(enemies.len());
    for Group {host, fly, owners} in groups {
        let a = actions.get(host);
        let start = a.map_or(3.0, |a| a["time"].as_f64().unwrap_or(0.0).max(0.0));
        let window = a.map_or(40.0, |a|
            a["count"].as_f64().unwrap_or(1.0).max(1.0) * a["interval"].as_f64().unwrap_or(0.0).max(0.0));
        let most = owners.iter().map(|(_, entries)| entries.len()).max().unwrap_or(1) as f64;
        let step = (window / most).max(0.05 * window).min(5.0);
        let route = a.and_then(|a| a["routeIndex"].as_i64()).unwrap_or_else(||
            routes.iter().position(|r| (r["motion"] == "FLY") == fly && r["motion"] != "E_NUM").unwrap_or(0) as i64);
        let route = if (route as usize) < routes.len() { route } else { 0 };
        for (offset, (owner, entries)) in owners.into_iter().enumerate() {
            let start = start + 0.5 * offset as f64;
            for (j, enemy) in entries.into_iter().enumerate() {
                let mut spec = json!({"time":start + j as f64 * step,"enemyKey":enemy["enemyKey"],
                    "routeIndex":route,"actionIndex":host,"count":1,"mods":enemy["mods"],
                    "sourcePlayerId":owner,"countInTotal":true});
                if enemy["tag"] == "bounty" { spec["tag"] = json!("bounty"); }
                if enemy["bounty"]["coins"].as_f64().is_some_and(|n| n > 0.0) {
                    spec["bounty"] = enemy["bounty"].clone();
                    if spec["bounty"]["ownerPlayerId"].is_null() { spec["bounty"]["ownerPlayerId"] = json!(owner); }
                }
                spawns.push(spec);
            }
        }
    }
    spawns.sort_by(|a,b| a["time"].as_f64().unwrap().total_cmp(&b["time"].as_f64().unwrap()));
    spawns
}

pub fn main_leaks(normal: &Value) -> usize {
    normal["leaked"].as_array().into_iter().flatten()
        .filter(|l| crate::jsv::truthy(Some(l)) && l["counted"] != false).count()
}

pub fn prepare_rescue<'a>(g: &Game<'a>, normal: &Value) -> Option<Game<'a>> {
    let enabled = STATE.with(|s| s.borrow().as_ref().is_some_and(|p| p.rescue_wave_copies > 0));
    (enabled && g.alive && main_leaks(normal) == 0).then(|| g.clone())
}

pub fn stress(mut shadow: Game, sim: &SimCtx, normal: &Value) {
    let copies = STATE.with(|s| s.borrow().as_ref().map_or(0, |s| s.rescue_wave_copies));
    let (data, round) = (shadow.d, shadow.round);
    let wave = teach::normal_wave(data, &shadow.setup, round);
    let template_id = data.config["unite"]["templates"]["1"].as_str().expect("missing one-helper unite template");
    let template = data.rec("waves", template_id).expect("missing one-helper unite wave");
    let mut candidates = Vec::new();
    for spawn in &wave.spawns {
        let Some(key) = spawn["enemyKey"].as_str() else { continue; };
        let Some(enemy) = sim.data.get_enemy(key) else { continue; };
        if spawn["countInTotal"] == false || enemy.not_count_in_total { continue; }
        let start = spawn["time"].as_f64().unwrap_or(0.0);
        let interval = spawn["interval"].as_f64().unwrap_or(0.0);
        for i in 0..spawn["count"].as_u64().unwrap_or(1).max(1) {
            candidates.push((start + interval * i as f64, spawn));
        }
    }
    if candidates.is_empty() { return; }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count = copies * candidates.len();
    let mut leaks = Vec::with_capacity(count);
    for seat in 0..copies {
        let id = format!("pressure-{seat}");
        for &(_, original) in &candidates {
            leaks.push(json!({"enemyKey":original["enemyKey"],"mods":original["mods"],"sourcePlayerId":id}));
        }
    }
    let spawns = unite_spawns(data, template, &leaks);
    assert_eq!(spawns.len(), count, "a pressure enemy was omitted from the unite wave");
    shadow.deploy_map_now();
    if shadow.legality_stale { shadow.recompute(); }
    let mut input = teach::battle_input(&shadow, &sim.seat, &shadow.board, &shadow.bonds);
    carry_unite_state(&mut input, normal);
    let mut ev = crate::ev::Ev { round: Some(round), battle_kind: Some("unite"), ..Default::default() };
    shadow.dispatch(crate::ev::Hook::BattleStart, &mut ev);
    input["contentInfo"] = teach::content_info(&shadow, "unite");
    let dp = &data.config["dp"];
    let seed = derive_seed(shadow.seed, &format!("u:{round}"));
    let spec = json!({
        "seed":seed,"kind":"unite","fieldId":"u","modeId":data.mode_id,"round":round,
        "stageId":shadow.stage_id,"rect":{"r0":9,"r1":12,"c0":0,"c1":10},"timeLimit":wave.time_limit,
        "players":[input],"spawns":spawns,"routes":template["routes"],"waveId":template_id,
        "enemyOverrides":wave.overrides,"flags":{"layerGainsEnabled":false,
            "dpInit":dp["init"].as_f64().unwrap_or(10.0),"dpPerSec":dp["perSec"].as_f64().unwrap_or(1.0),
            "dpMax":dp["max"].as_f64().unwrap_or(99.0)},
    });
    let (_, killed, spawned) = crate::wolf_battle::ordinary(spec);
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let s = state.as_mut().unwrap();
        s.added = count;
        s.cleared = killed.min(count);
        (s.spawned, s.last_spawn) = spawned;
    });
}

fn observe_elites(g: &Game, s: &mut Pressure) {
    for p in g.board.v.iter().map(|(_,p)| p).chain(g.hand.iter().flatten()).chain(g.temp.iter().flatten()) {
        if p.kind == Kind::Chess { s.owned.insert(g.d.base_chess(p.id)); }
        if p.kind == Kind::Chess && g.d.ch(p.id).is_golden {
            s.elites.insert(g.d.base_chess(p.id));
        }
    }
}


pub fn source_before(g:&Game,a:&Act)->Option<(CId,String)>{
    let (Kind::Chess,id)=selectable(g,a)? else{return None};
    let source=match a {Act::Buy(_)=>"shop".to_string(),_=>format!("offer/{}",g.offers[0].source)};
    Some((g.d.base_chess(id),source))
}
fn track(g:&Game,s:&mut Pressure,source:Option<(CId,String)>,battle:bool){
    if s.support_mult==0{return}
    for (p,on) in g.board.v.iter().map(|(_,p)|(p,true)).chain(g.hand.iter().flatten().chain(g.temp.iter().flatten()).map(|p|(p,false))){
        if p.kind!=Kind::Chess {continue}
        let id=g.d.base_chess(p.id);
        let name=g.d.ch(id).name.as_str();
        if !matches!(name,"Mon3tr"|"阿米娅"|"凛御银灰"|"佩佩"|"华法琳"|"空弦"|"薇薇安娜"|"维什戴尔"|"莫菲丝"|"荒芜拉普兰德"|"魔王"|"耶拉"|"霍尔海雅"|"缪尔赛思"){continue}
        let v=s.tracked.entry(p.uid).or_insert_with(||{
            let tag=source.as_ref().filter(|(k,_)|*k==id).map(|(_,x)|x.as_str())
                .unwrap_or(if g.d.ch(p.id).is_golden {"elite"}else{"other"});
            s.usage.push(json!([name,"get",tag]));
            (name.to_owned(),g.round,false)
        });
        if on && battle && !v.2 {
            s.usage.push(json!([name,"first",g.round-v.1]));
            v.2=true;
        }
    }
}
pub fn record_action(g: &Game, act: &Act, purchase: Option<CId>, spent: f64, src:Option<(CId,String)>) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(s) = state.as_mut() else { return; };
        if route(s) && matches!(act,Act::Bench(_)){s.swap_round=g.round;}
        if let Act::Sell(uid)=act {
            if let Some((name,turn,used))=s.tracked.remove(uid){
                s.usage.push(json!([name,"sell",if used {"played"}else if turn==g.round {"same"}else{"unused"}]));
            }
        }
        track(g,s,src,false);
        let audit = &mut s.shop_audit;
        match act {
            Act::Buy(i) => {
                if let Some(id) = purchase {
                    s.purchases.push(g.d.base_chess(id));
                    audit.tiers.entry(g.d.chess_tier(id)).or_default()[2] += 1;
                    audit.spent[0] += spent;
                } else { audit.spent[1] += spent; }
                if let Some(slot) = audit.slots.get_mut(*i) { *slot = None; }
            },
            Act::Refresh => { audit.slots.clear(); audit.spent[2] += spent; },
            Act::Level => { audit.levels.push(g.shop.level); audit.spent[3] += spent; },
            _ => {}
        }
        observe_elites(g, s);
    });
}

pub fn audit_inventory(g: &Game) {
    STATE.with(|state| {
        if let Some(s) = state.borrow_mut().as_mut() { observe_elites(g, s); track(g,s,None,false); }
    });
}
pub fn record_lineup(g: &Game) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(s) = state.as_mut() else { return; };
        observe_elites(g, s);
        let field: std::collections::BTreeSet<_> = g.board.v.iter()
            .filter(|(_,p)| p.kind == Kind::Chess).map(|(_,p)| g.d.base_chess(p.id)).collect();
        let ids: std::collections::BTreeSet<_> = s.purchases.iter().chain(&s.owned).chain(&s.elites).chain(&field).copied().collect();
        if route(s){mark_route(g,s);}else if combo(s){mark_combo(g,s);}else if let Some(name)=s.course.first() {
            let same=|p:&crate::game::Piece| p.kind==Kind::Chess && g.d.ch(g.d.base_chess(p.id)).name==*name;
            let on=g.board.v.iter().any(|(_,p)|same(p));
            let held=on || g.hand.iter().flatten().any(same);
            let (_,force)=course_rule(g,name,s.attended);
            s.course_stat=json!([name,held,on,force,s.attended]);
            if on && force && s.course_round!=g.round {s.attended+=1;s.course_round=g.round;}
        }
        track(g,s,None,true);
        let component = |p: &crate::game::Piece| -> u8 {
                if p.kind != Kind::Chess { return 0; }
                match g.d.ch(g.d.base_chess(p.id)).name.as_str() {
                    "Mon3tr" => 1, "华法琳" => if g.d.ch(p.id).is_golden { 4 } else { 2 },
                    "阿米娅" => 8, "薇薇安娜" => 16, "凛御银灰" => 32, "佩佩" => 64, "空弦" => 128,
                    _ => 0,
                }
            };
        if s.support_mult>0 { s.support_end=json!(guide(g));
        s.geometry=center_geometry(g);
            s.pair_bonds=json!(g.d.bond_ids.iter().copied().filter(|b|
                !g.disabled_bonds.contains(b) && !g.static_inactive_bonds.contains(b)
                && g.bonds[*b as usize].as_ref().is_some_and(|v| !v.active && v.count>=2.)
            ).map(|b|g.d.bond(b).id.clone()).collect::<Vec<_>>());
            s.leith_banned=g.d.bid("lethaniaShip").is_some_and(|b| g.disabled_bonds.contains(&b) || g.static_inactive_bonds.contains(&b)); }
        s.courtyard_field = g.board.v.iter().fold(0, |m,(_,p)| m | component(p));
        s.courtyard_mask = g.hand.iter().flatten().fold(s.courtyard_field, |m,p| m | component(p));
        s.battle_start = if g.round == g.d.boss_round() || Some(g.round) == g.d.hidden_round() {
            let layers: serde_json::Map<String, Value> = g.bonds.iter().enumerate()
                .filter_map(|(i,b)| b.as_ref().filter(|s| s.active)
                    .map(|s| (g.d.bond(i as u8).id.clone(), json!(s.layers)))).collect();
            Value::Object(layers)
        } else { Value::Null };
        s.roster = Value::Array(ids.into_iter().map(|id| {
            let c = g.d.ch(id);
            let bonds: Vec<_> = c.bonds.iter().map(|&b| &g.d.bond(b).id).collect();
            json!([c.id,c.name,bonds,s.purchases.iter().filter(|&&i| i == id).count(),
                   field.contains(&id),s.elites.contains(&id)])
        }).collect());
    });
}

pub fn accepted(g: &Game, act: &Act, paid: bool) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let s = state.as_mut().unwrap();
        s.paid += i64::from(paid);
        if let Act::Field(uid) = act {
            if g.piece(*uid).is_some_and(|p| p.kind == Kind::Token) { s.reserve_deploys += 1; }
            else { s.field_actions += 1; }
        }
    });
}

pub fn save_prep(g: &mut Game, chose_end: bool, invalid_limit: bool) { mu_check(g,false);
    capture_operation_start(g);
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(s) = state.as_mut() else { return; };
        s.vacancies = (g.deploy_cap() - g.deploy_count()).max(0) as usize;
        let bench: Vec<_> = g.hand.iter().flatten().filter(|p| p.kind == Kind::Chess).map(|p| p.uid).collect();
        s.bench = bench.len();
        s.can_field_at_end = s.vacancies > 0 && bench.into_iter().any(|uid| g.prep_field_tile(uid).is_some());
        s.prep_end = if chose_end { "policy" } else if invalid_limit { "invalidLimit" } else { "stepLimit" };
        s.funds = g.funds;
        let a = &s.shop_audit;
        s.shop_report = json!({"level":g.shop.level,"tiers":a.tiers,"upgrades":a.levels,
            "legalLevels":a.legal_levels,"decisions":a.decisions,"spent":a.spent});
        for seat in std::mem::take(&mut s.teammates_after_prep) {
            s.teammates[seat].operate(g.d, &mut g.pool, g.round);
        }
        s.teammate_minor_only_cards = s.teammates.iter().flat_map(|t| &t.pieces).filter(|p| {
            let bonds = &g.d.ch(g.d.base_chess(p.id)).bonds;
            !bonds.is_empty() && bonds.iter().all(|&b| !g.d.bond(b).is_core)
        }).map(|p| p.copies).sum();
    });
}

pub fn report(mut row: Value) {
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let s = state.as_mut().unwrap();
        row["operationStartLayers"] = s.operation_start_layers.clone().unwrap_or(Value::Null);
        row["pressureAdded"] = json!(s.added);
        row["pressureCleared"] = json!(s.cleared);
        row["pressureSpawned"] = json!(s.spawned);
        row["pressureLastSpawnSeconds"] = json!(s.last_spawn);
        row["reservedCards"] = json!(s.teammates.iter().flat_map(|t| &t.pieces).map(|p| p.copies).sum::<i64>());
        row["teammateMinorOnlyCards"] = json!(s.teammate_minor_only_cards);
        row["teammateElites"] = json!(s.teammates.iter().flat_map(|t| &t.pieces).filter(|p| p.copies > 1).count());
        row["teammateHoldings"] = json!(s.teammates.iter().map(|t| json!({
            "level": t.level, "pieces": t.pieces.len(),
            "coreBond": t.core_bond, "minorBonds": t.minor_bonds,
            "elites": t.pieces.iter().filter(|p| p.copies > 1).count(),
            "cards": t.pieces.iter().map(|p| p.copies).sum::<i64>()
        })).collect::<Vec<_>>());
        row["unspentFunds"] = json!(s.funds);
        row["paidRefreshes"] = json!(s.paid);
        row["fieldActions"] = json!(s.field_actions);
        row["operatorRoster"] = s.roster.take();
        row["battleStartBonds"] = s.battle_start.take();
        if !s.course_stat.is_null(){row["course"]=s.course_stat.take();}
        row["courtyardMask"] = json!(s.courtyard_mask);
        row["courtyardField"] = json!(s.courtyard_field); if s.support_mult>0 { row["guideEnd"]=s.support_end.take();
        row["centerGains"]=crate::wolf_battle::LAST.with(|v|v.take());
        row["muGrants"]=json!(s.mu_count);
        row["muHits"]=json!(std::mem::take(&mut s.mu_hits));
        row["geometry"]=s.geometry.take(); row["pairBonds"]=s.pair_bonds.take(); row["leithBanned"]=json!(s.leith_banned); row["usage"]=json!(std::mem::take(&mut s.usage)); }
        row["shopAudit"] = s.shop_report.take();
        row["reserveDeploys"] = json!(s.reserve_deploys);
        row["endBlocked"] = json!(s.end_blocked);
        row["vacancies"] = json!(s.vacancies);
        row["benchChess"] = json!(s.bench);
        row["canFieldAtEnd"] = json!(s.can_field_at_end);
        row["prepEnd"] = json!(s.prep_end);
        row["layoutCandidates"] = json!(s.layout_candidates);
        row["localGroups"] = json!(s.local_groups);
        row["localValid"] = json!(s.local_valid);
        row["localFailed"] = json!(s.local_failed);
        row["layoutFallback"] = json!(s.layout_fallback);
        row["autoSummons"] = json!(s.auto_summons);
        row["learnedSummons"] = json!(s.learned_summons);
        row["availableSummons"] = json!(s.available_summons);
        if let Some(diagnosis) = s.layout_diagnoses.iter_mut().find(|d| d["round"] == row["round"]) {
            let selected = diagnosis["selectedIndex"].as_u64().unwrap() as usize;
            let candidate = &diagnosis["candidates"][selected];
            let equal = |key: &str, tolerance: f64| {
                (candidate[key].as_f64().unwrap() - row[key].as_f64().unwrap()).abs() <= tolerance
            };
            let replay_matches = candidate["won"] == row["won"] && equal("damageHp", 0.01)
                && equal("poolMaxHp", 0.01) && equal("battleSeconds", 1e-6) && equal("remainingLife", 1e-6);
            diagnosis["selectedReplayMatchesActual"] = json!(replay_matches);
            diagnosis["actual"] = json!({"won":row["won"],"damageHp":row["damageHp"],
                "poolMaxHp":row["poolMaxHp"],"damageFraction":row["damageFraction"],
                "battleSeconds":row["battleSeconds"],"remainingLife":row["remainingLife"]});
        }
        s.events.push(row);
    });
}

pub fn boss_hp(g: &Game, boss: &str, default: f64, count: usize) -> f64 {
    let _ = default;
    let row = g.d.rec("bosses", boss).expect("missing multiplayer boss");
    let mode = &g.d.mode["bossHpScale"];
    let config = &g.d.config["bossHpScale"];
    let key = mode["bloodPointKey"].as_str().or(config["bloodPointKey"].as_str()).unwrap_or("bloodPoint");
    let diff = g.d.mode["difficulty"].as_str().unwrap_or("");
    let base = row["bloodByMode"][&g.d.mode_id].as_f64()
        .or(row[key].as_f64()).or(row[key][diff].as_f64())
        .or(row["bloodPoint"][diff].as_f64()).expect("missing multiplayer boss HP");
    let number = |key: &str, fallback: f64| mode[key].as_f64().filter(|x| *x > 0.0)
        .or(config[key].as_f64().filter(|x| *x > 0.0)).unwrap_or(fallback);
    let flag = |key: &str, fallback: bool| mode[key].as_bool().or(config[key].as_bool()).unwrap_or(fallback);
    let full = number("aliveFull", 4.0).floor().max(1.0);

    let var = if Some(g.round) == g.d.hidden_round() { "WOLF5_CORE_HP" } else { "WOLF5_BOSS_HP" };
    let alive = std::env::var(var).map(|s| s.parse::<f64>().expect("invalid HP multiplier"))
        .unwrap_or(count as f64).clamp(1.0, full);
    let share = number("coop", 1.0) * if flag("perPlayer", true) { alive }
        else if flag("aliveScaling", false) { alive / full } else { 1.0 };
    // Preserve integer pool rounding and the original four-seat path.
    let per_player = base * share / alive;
    crate::realfix::pool_extra(per_player, alive as usize).map(|hp| {
        if alive.fract() == 0.0 { hp } else { (per_player * (100.0 * alive + 1.0) / 100.0).floor() }
    })
        .unwrap_or_else(|| (base * share).round()).max(1.0)
}

pub fn config() -> Cfg {
    Cfg {greedy: true, phi: 0., no_hunt: true, hard_ban: 0., salt: 0., trace: false,
        teach: None, teach_battles: false, real: true, real_scale: 1., real_tb: true, pick: None,
        gen: None, l14: false, diy: true, band: env::DEFAULT_BAND.into()}
}

pub fn serve() {
    crate::training_bridge::enable();
    let model = std::env::var("COOP_BASE_MODEL").expect("COOP_BASE_MODEL");
    let sh = Shared::load(Some(&model));

    crate::wolf_battle::init();
    send(&json!({"event":"ready","policyAbi":POLICY_ABI,"battleCore":"simcore-0.3.1","mode":sh.d.mode_id,"seats":1,"hiddenRound":sh.d.hidden_round()}));
    while let Some(req) = read() {
        if req["command"] == "close" { break; }
        if req["command"]=="courseScan" {
            let d=&sh.d;
            let result:Vec<u16>=req["seeds"].as_array().unwrap().iter().map(|v|{
                let _view=crate::diy::ViewGuard::new();
                let mut g=Game::new(d,v.as_u64().unwrap() as u32);
                if let Some((groups,None))=g.bond_choice.clone(){
                    g.disabled_bonds.extend(groups[1].iter().copied());
                    g.banned_chess=crate::pool::banned_chess_for_bonds(d,&g.disabled_bonds,&g.static_inactive_bonds);
                    g.pool=crate::pool::SharedPool::new(d,&g.banned_chess);
                    g.bond_choice=Some((groups,Some(0)));
                }
                g.band_id=Some(env::DEFAULT_BAND.into());
                g.phase=Phase::CustomCheck;
                let tab = sh.diy.expect("ECON_DIY=1 without the 自选 table");
        let mut bst = crate::diy::BringSt { tier: 5, picks: vec![], used_owned: vec![], off: g.diy_off(), tab };
        let mut nsteps: Vec<usize> = vec![];
        for tier in crate::diy::DIY_TIERS {
            if !crate::diy::tier_on(tier) { continue; } // ECON_DIY_TIERS
            bst.tier = tier;
            loop {
                let cands = g.diy_candidates(&sh.tabs, &bst);
                if cands.len() == 1 { break; } // the tier is full or has nothing to bring: no decision
                let Some(k)=cands.iter().position(|c| matches!(c.act, Act::Diy(ti,ci) if tab.tiers[ti].cands[ci].char_id!="char_1050_chen3")) else {break};
    let (ti, ci) = match cands[k].act { Act::Diy(ti, ci) => (ti, ci), _ => break };
                let si = bst.picks.iter().filter(|p| p.tier == tier).count();
                let t = &tab.tiers[ti];
                let base_c = t.slots[si];
                bst.picks.push(crate::diy::DiyPick { base: base_c, golden: d.ch_raw(base_c).golden.unwrap(), tier, ti, ci, si });
                if !t.cands[ci].proto { bst.used_owned.push(t.cands[ci].char_id.clone()); }
            }
        }
        g.diy_apply(&bst);
                let mut mask=0u16;
                for (id,_,_) in g.diy_stock_entries(){
                    if !g.banned_chess.contains(&id)&& !g.chess_excluded(id){
                        if let Some(j)=support_id(&g,id){mask|=1<<j;}
                    }
                }
                for &id in &d.visible_chess{
                    let c=d.ch(id);
                    if c.is_diy||c.is_golden||g.banned_chess.contains(&id)||g.chess_excluded(id){continue}
                    if c.name=="荒芜拉普兰德"{mask|=4;}
                    if let Some(j)=["空弦","霍尔海雅","佩佩","凛御银灰","华法琳","阿米娅","Mon3tr","耶拉","魔王","缪尔赛思"].iter().position(|&n|n==c.name){mask|=1<<(3+j);}
                }
                mask
            }).collect();
            send(&json!({"event":"courseScan","masks":result}));continue;
        }
        if req["command"]=="auditKjerag" {
            let d=&sh.d;
            let mut results=Vec::new();
            for third in ["魔王","耶拉"] {
                let mut g=Game::new(d,884215730);
                g.round=d.hidden_round().unwrap();g.phase=Phase::Prep;g.shop.level=6;
                g.band_id=Some(env::DEFAULT_BAND.into());
                let mut s=Pressure{course:vec!["K".into(),"空弦".into(),"hard".into()],..Default::default()};
                let mut uids=vec![];
                for n in ["荒芜拉普兰德","凛御银灰",third]{
                    let id=*d.visible_chess.iter().find(|&&i|!d.ch(i).is_golden&&d.ch(i).name==n).unwrap();
                    let p=g.new_piece(Kind::Chess,id);
                    uids.push(p.uid);
                    g.stow(p,false,None).unwrap();
                }
                let mut gear_ids=Vec::new();
                for k in [1,2]{
                    let id=(0..d.items.len() as u16).find(|&i|gear(&g,6,i)==k && d.it(i).item_type=="EQUIP").unwrap();
                    let p=g.new_piece(Kind::Item,id);
                    gear_ids.push(p.uid);
                    g.stow(p,false,None).unwrap();
                }
                g.bonds=g.compute_bonds();
                let mk=|act|Cand{t:0,a:0,b:0,i:0,y:0,dy:[0.;cands::DYN_MAX],act};
                let mut protect=vec![mk(Act::End),mk(Act::Destroy(gear_ids[0])),mk(Act::Equip(gear_ids[1],uids[1],None))];
                for &u in &uids {protect.push(mk(Act::Sell(u)))}
                kj_mask(&g,false,&mut protect);
                assert_eq!(protect.len(),1);
                let mut path=Vec::new();
                for _ in 0..7{
                    let mut options=vec![mk(Act::End)];
                    for p in g.hand.iter().flatten(){options.push(mk(Act::Field(p.uid)))}
                    for it in g.visible_items(){options.push(mk(Act::Equip(it.uid,uids[0],None)))}
                    for &u in &uids {options.push(mk(Act::Sell(u)));options.push(mk(Act::Bench(u)))}
                    route_mask(&g,&mut s,&mut options);
                    if options.len()==1 && options[0].act==Act::End{break}
                    let act=&options[0].act;
                    assert!(matches!(act,Act::Equip(..)|Act::Field(_)));
                    path.push(act.kind());
                    assert!(g.apply_cand(act));
                    g.bonds=g.compute_bonds();
                }
                results.push(json!([third,path,guide(&g)[10],g.bond_active(d.bid("kjeragShip").unwrap())]));
            }
            send(&json!({"event":"auditKjerag","results":results}));continue;
        }
        if req["command"]=="auditCenter" {
            let d=&sh.d;
            let sim=env::sim_ctx();
            let mut g=Game::new(d,req["seed"].as_u64().unwrap_or(884215730) as u32);
            g.round=8;g.phase=Phase::Prep;g.band_id=Some(env::DEFAULT_BAND.into());
            g.wave=Some(crate::waves::build_normal_wave(d,&g.setup,g.round));
            g.shop.level=6;g.lp=18.;
            STATE.with(|s|*s.borrow_mut()=Some(Pressure{joint_layout:true,support_mult:1,..Default::default()}));
            for (n,k,dir) in [("空弦",(10,6),"RIGHT"),("华法琳",(10,5),"RIGHT"),("阿米娅",(11,6),"DOWN"),("蓝毒",(9,5),"RIGHT"),("灰喉",(12,5),"RIGHT"),("霍尔海雅",(11,5),"RIGHT")]{
                let id=*d.visible_chess.iter().find(|&&i|!d.ch(i).is_golden&&d.ch(i).name==n).unwrap();
                let mut p=g.new_piece(Kind::Chess,id);p.dir=crate::game::Dir::parse(dir);g.board.set(k,p);
            }
            g.bonds=g.compute_bonds();
            let plan=json!(g.board.v.iter().map(|(k,p)|json!([p.uid,crate::game::key_str(*k),p.dir.unwrap().as_str()])).collect::<Vec<_>>());
            let rehearsal=local_rehearse(&g,&sim,18.,&plan);
            record_lineup(&g);
            let pp=teach::run_normal_live(&mut g,&sim);
            let geometry=STATE.with(|s|s.borrow_mut().take().unwrap().geometry);
            let gains=crate::wolf_battle::LAST.with(|v|v.take());
            let active:Vec<_>=d.bond_ids.iter().filter(|&&b|g.bond_active(b)).map(|&b|d.bond(b).id.clone()).collect();
            send(&json!({"event":"auditCenter","trial":rehearsal,"phase":"normal","geometry":geometry,"centerGains":gains,"active":active,"layers":pp["layerGains"]}));continue;
        }
        if req["command"] == "leithScan" {
            let d=&sh.d;
            let id=d.bid("lethaniaShip").expect("missing lethaniaShip");
            let start=req["start"].as_u64().unwrap();
            let count=req["count"].as_u64().unwrap();
            assert!(start>0 && count<=8192 && start+count<=1u64<<32);
            let flags:Vec<bool>=(start..start+count).map(|seed|{
                let mut rng=Rng::new(derive_seed(seed as u32,"setup"));
                let _waves=crate::waves::setup_match_waves(d,&mut rng);
                let bans=crate::pool::draw_disabled_bonds(d,&mut rng);
                bans.drawn.contains(&id) || bans.static_off.contains(&id)
            }).collect();
            send(&json!({"event":"leithScan","banned":flags}));
            continue;
        }
        if req["command"] == "auditSummons" {
            send(&audit_summons(&sh, req["seed"].as_u64().unwrap_or(884215730) as u32, &req["roster"]));
            continue;
        }
        if req["command"] == "snapshot" {
            crate::gen::gpu_snapshot(&req);
            let net=attn::AttnNet::load(req["path"].as_str().unwrap());
            SNAPSHOT.with(|cell| *cell.borrow_mut()=Some((net,Default::default())));
            let placement=req["placement"].as_str().map(|file|{
                let net=crate::gen::GenRs::load(file).expect("Wolf placement snapshot");
                let width=req["width"].as_u64().unwrap() as usize;
                let count=req["count"].as_u64().unwrap() as usize;
                assert!(width>0);
                (net,width,count)
            });
            PLACEMENT.with(|v| *v.borrow_mut()=placement);
            send(&json!({"event":"loaded"}));
            continue;
        }
        assert_eq!(req["command"], "game");
        let seed = req["seed"].as_u64().expect("seed") as u32;
        let rescue_wave_copies = req["rescueWaveCopies"].as_u64().expect("rescueWaveCopies");
        let diagnose = req["layoutDiagnosis"].as_str().unwrap_or("");
        assert!(rescue_wave_copies <= 3, "rescueWaveCopies must be between 0 and 3");
        STATE.with(|s| *s.borrow_mut() = Some(Pressure {
            curriculum_life: req["trainingLife"].as_i64().filter(|hp| (18..=148).contains(hp)),
            course: serde_json::from_value(req["course"].clone()).unwrap_or_default(),
            attended:0, course_round:-1,swap_round:-1, course_stat:Value::Null,
            focus_layout: req["focusLayout"].as_bool().unwrap_or(false),
            leith_banned: false,
            support_mult: req["supportMultiplier"].as_u64().unwrap_or(0) as u8,
            courtyard_bias: req["courtyardBias"].as_f64().unwrap_or(0.) as f32,
            level_bias: req["levelBias"].as_f64().filter(|b| (0.0..=4.5).contains(b)).map(|b| b as f32),
            native_rng: (req["nativeEcon"]==true).then(||Rng::new(derive_seed(seed,"wolf-policy"))),
            train: req["train"].as_bool().unwrap_or(false), parity: req["parity"] == true,
            joint_layout: req["jointLayout"] == true,
            learn_summons: req["learnSummons"] == true,
            local_normal_fraction: req["localNormalFraction"].as_f64().unwrap_or(0.0).clamp(0.0,1.0),
            local_boss_fraction: req["localBossFraction"].as_f64().unwrap_or(0.0).clamp(0.0,1.0),
            copies: req["copies"].as_bool().unwrap_or(true), rescue_wave_copies: rescue_wave_copies as usize,
            forced_first: req["forcedFirst"].as_bool().unwrap_or(true),
            require_deployment: req["requireDeployment"].as_bool().unwrap_or(true),
            diagnose_core: matches!(diagnose, "core" | "both"), diagnose_leader: matches!(diagnose, "leader" | "both"),
            ..Default::default()
        }));
        let out = env::run_game(&sh, &config(), seed, None);
        let state = STATE.with(|s| s.borrow_mut().take().unwrap());
        let result: Value = serde_json::from_str(out.real.as_deref().expect("real result")).unwrap();
        let hidden = sh.d.hidden_round().is_some() && sh.d.config["hiddenCore"]["difficulties"]
            .as_array().is_some_and(|a| a.contains(&sh.d.mode["difficulty"]));
        let mut line = json!({"event":"done","seed":seed,"result":result,"rounds":state.events,
            "opening":out.diy,"nativeSeconds":state.native_seconds,"layoutDiagnoses":state.layout_diagnoses,"hiddenAvailable":hidden,"initialLife":state.curriculum_life.unwrap_or_else(||sh.d.start_lp(env::DEFAULT_BAND)),"error":out.err}).to_string();
        line.pop();
        line.reserve(20 + state.native_rows.iter().map(|r| r.len()+1).sum::<usize>());
        line.push_str(r#","nativeRows":["#);
        for (i,row) in state.native_rows.into_iter().enumerate() {
            if i != 0 { line.push(','); }
            line.push_str(&row);
        }
        line.push_str("]}");
        println!("{}",line);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
    }
}

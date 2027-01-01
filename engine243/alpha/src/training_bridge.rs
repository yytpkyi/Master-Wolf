//! A local request/reply boundary for independently trained policies.
use crate::econ::cands::{Act, Cand, Ctx};
use crate::econ::encode::St;
use crate::econ::score::ScoreOut;
#[path = "wolf_teacher.rs"]
pub(crate) mod wolf_teacher;
use crate::env::{self, Cfg, Shared};
use crate::game::{Dir, Game, Kind, Piece};
use crate::teach::{self, Plan, Teacher, TeachCfg};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write};

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static PHASE: Cell<u8> = const { Cell::new(0) };
    static FILL_DEPLOYMENT: Cell<bool> = const { Cell::new(false) };
    static ROUNDS: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn enable() { ON.with(|v| v.set(true)); }
pub fn enabled() -> bool { ON.with(Cell::get) }

pub(crate) fn send(value: &Value) {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value).expect("write training event");
    out.write_all(b"\n").expect("write training newline");
    out.flush().expect("flush training event");
}

pub(crate) fn read() -> Option<Value> {
    let mut line = String::new();
    if io::stdin().read_line(&mut line).expect("read training reply") == 0 { return None; }
    Some(serde_json::from_str(&line).expect("decode training reply"))
}

pub(crate) fn ask(value: Value) -> Value {
    send(&value);
    read().expect("Python closed the engine during a game")
}

fn selected(reply: &Value, count: usize) -> usize {
    let index = reply["index"].as_u64().expect("missing action index") as usize;
    assert!(index < count, "action index outside candidates");
    index
}

fn piece_row(g: &Game, p: &Piece, at: Option<(i32, i32)>, zone: &str) -> Value {
    let rec = g.d.ch(p.id);
    let bonds = crate::bonds::piece_bonds(g.d, p).into_iter().map(|bid| {
        let state = g.bonds[bid as usize].as_ref();
        json!([g.d.bond(bid).id, state.map(|x| x.active).unwrap_or(false)])
    }).collect::<Vec<_>>();
    let mut row = json!({"uid": p.uid, "id": rec.id, "name": rec.raw["name"], "zone": zone,
        "charId": rec.char_id, "rarity": rec.raw["rarity"],
        "at": at, "dir": p.dir.map(|d| d.as_str()), "elite": rec.is_golden,
        "tier": g.d.chess_tier(p.id), "bought": p.bought_round, "class": rec.position,
        "bonds": bonds, "items": p.items.iter().map(|item| g.d.it(item.id).id.as_str()).collect::<Vec<_>>()});
    env::sim_ctx().seat.loadout_fields(g, p.id, row.as_object_mut().unwrap());
    if row["diy"].is_object() {
        row["record"] = json!({"profession":rec.profession, "subProfessionId":rec.raw["subProfessionId"],
            "stats":rec.stats, "canHitFly":rec.raw["canHitFly"], "rangeGrid":rec.raw["rangeGrid"],
            "skill":rec.raw["skill"]});
    }
    row
}

fn state(g: &mut Game) -> Value {
    let level = g.d.mode_id.trim_start_matches("mode_single_").parse::<u8>().unwrap();
    let mut units = Vec::new();
    for &(at, ref p) in &g.board.v {
        if p.kind == Kind::Chess { units.push(piece_row(g, p, Some(at), "field")); }
    }
    for p in g.hand.iter().chain(g.temp.iter()).flatten().filter(|p| p.kind == Kind::Chess) {
        units.push(piece_row(g, p, None, "bench"));
    }
    let map = g.deploy_map_now();
    let phase = if Some(g.round) == g.d.hidden_round() { "hidden" }
        else if g.round == g.d.boss_round() { "boss" } else { "normal" };
    // Gate labels are derived from the visible entry, never from internal
    // template slot labels or the route that the enemy will later follow.
    let wave = if phase == "normal" {
        teach::normal_wave(g.d,&g.setup,g.round)
    } else {
        let id = if phase == "hidden" { g.setup.hidden_boss_id.as_deref() } else { g.boss_id.as_deref() };
        teach::boss_wave(g.d,&g.setup,g.round,id.unwrap_or_default())
    };
    let preview_spawns = teach::with_bounties(g.d,g.round,&wave,&g.bounties,"ai_0");
    let mut counts = BTreeMap::<(&str, &str), i64>::new();
    for s in &preview_spawns {
        if s["tag"].as_str() == Some("part") { continue; }
        let Some(enemy) = s["enemyKey"].as_str() else { continue };
        let route = s["routeIndex"].as_u64().unwrap_or(0) as usize;
        let r = wave.routes[route]["start"][0].as_i64();
        let gate = match r { Some(x) if x + if phase != "normal" {13} else {6} >=18 => "upper",
            Some(_) => "lower", None => "unknown" };
        *counts.entry((enemy,gate)).or_default() += s["count"].as_i64().unwrap_or(1).max(1);
    }
    let preview = counts.into_iter().flat_map(|((enemy, slot), n)| {
        let mut rng = crate::rng::Rng::new(crate::rng::derive_seed(g.seed, &format!("screen-preview:{}:{enemy}:{slot}", g.round)));
        let unknown = (0..n).filter(|_| rng.next() < 0.1).count() as i64;
        [(n - unknown, Some(enemy)), (unknown, None)].into_iter()
            .filter(|(n, _)| *n > 0).map(move |(n, key)| json!([key, slot, n]))
    }).collect::<Vec<_>>();
    let market: Vec<_> = g.shop.slots.clone().iter().map(|slot| slot.as_ref().map(|s| {
        let id = if s.kind == Kind::Chess { g.d.ch(s.id).id.clone() } else { g.d.it(s.id).id.clone() };
        let char_id = if s.kind == Kind::Chess { g.d.ch(s.id).char_id.clone() } else { None };
        json!({"id": id, "charId": char_id, "item": s.kind == Kind::Item, "price": g.price_of(s), "sold": s.sold, "frozen": s.frozen})
    })).collect();
    let bonds = g.d.bonds.iter().enumerate().map(|(i, b)| {
        let s = g.bonds[i].as_ref();
        json!({"id": b.id, "count": s.map(|x| x.count).unwrap_or(0.0), "active": s.map(|x| x.active).unwrap_or(false),
            "tier": s.map(|x| x.tier).unwrap_or(0), "layers": s.map(|x| x.layers).unwrap_or(0.0),
            "banned": g.disabled_bonds.contains(&(i as u8)) || g.static_inactive_bonds.contains(&(i as u8)),
            "thresholds": b.thresholds})
    }).collect::<Vec<_>>();
    json!({"level": level, "round": g.round, "phase": phase, "stage": g.stage_id,
        "boss": if phase == "hidden" { g.setup.hidden_boss_id.as_ref() } else if phase == "boss" { g.boss_id.as_ref() } else { None },
        "life": g.lp, "funds": g.funds, "shopLevel": g.shop.level, "upgrade": g.shop.upgrade_price,
        "freeRefresh": g.shop.free_refreshes, "cap": g.deploy_cap(),
        "benchFree": g.hand.iter().filter(|item| item.is_none()).count(), "units": units,
        "bonds": bonds, "market": market, "enemies": preview, "extraWave": !g.bounties.is_empty(),
        "deploy": map, "summons": g.board.v.iter().filter(|(_, p)| p.kind == Kind::Token).map(|(at, _)| at).collect::<Vec<_>>(),
        "items": g.item_cards().iter().map(|p| json!([p.uid, g.d.it(p.id).id])).collect::<Vec<_>>()})
}

fn action(g: &Game, candidate: &Cand, cards: &[Value]) -> Value {
    let a = &candidate.act;
    let (u, v) = match a {
        Act::Sell(u) | Act::Field(u) | Act::Bench(u) | Act::Destroy(u) => (Some(*u), None),
        Act::Link(u,v) | Act::Equip(u,v,_) => (Some(*u), Some(*v)),
        _ => (None,None),
    };
    let name = |p: &Piece| match p.kind { Kind::Chess => g.d.ch(p.id).id.as_str(), Kind::Item => g.d.it(p.id).id.as_str(), _ => "" };
    let unit = u.and_then(|u| g.piece(u)).map(name);
    let target = v.and_then(|v| g.piece(v)).map(name);
    let (slot, reward) = match a {
        Act::Buy(i) => (Some(*i), None),
        Act::Offer(i) => (None, g.offers.first().and_then(|o| o.slots.get(*i)).map(|s| json!({
            "id": if s.kind == Kind::Chess { &g.d.ch(s.id).id } else { &g.d.it(s.id).id },
            "kind": if s.kind == Kind::Chess { "chess" } else { "item" }, "price": s.price}))),
        Act::Card(i) => (None, cards.get(*i).cloned()),
        _ => (None, None),
    };
    json!({"type": a.kind(), "u": u, "v": v, "unit": unit, "target": target, "slot": slot,
        "reward": reward, "args": [candidate.a,candidate.b,candidate.i,candidate.y],
        "numbers": candidate.dyv()})
}

fn choice(g: &mut Game, phase: &str, cands: &[Cand], cards: &[Value], teacher: Option<Vec<f32>>) -> usize {
    let options: Vec<_> = cands.iter().map(|c| action(g, c, cards)).collect();
    let index = selected(&ask(json!({"event":"decision","phase":phase,"state":state(g),"options":options,"teacherLogits":teacher})), cands.len());
    if phase == "card" { accepted(g, &cands[index].act, true, false); }
    index
}

pub fn choose(g: &mut Game, sh: &Shared, ctx: &Ctx, st: &St, phase: &str, cands: &[Cand], last: Option<&ScoreOut>) -> usize {
    if crate::coop_eval::active() { return crate::coop_eval::choose(g, sh, ctx, st, phase, cands, last); }
    if crate::pressure::active() { return crate::pressure::choose(g, sh, ctx, st, phase, cands, last); }
    let labels = wolf_teacher::logits(g, sh, ctx, st, phase, cands, last);
    choice(g, phase, cands, &[], labels)
}
pub fn cards(g: &mut Game, sh: &Shared, ctx: &Ctx, st: &St, cands: &[Cand], cards: &[Value], last: Option<&ScoreOut>) -> usize {
    if crate::coop_eval::active() { return crate::coop_eval::choose(g, sh, ctx, st, "card", cands, last); }
    if crate::pressure::active() { return crate::pressure::choose(g, sh, ctx, st, "card", cands, last); }
    let labels = wolf_teacher::logits(g, sh, ctx, st, "card", cands, last);
    choice(g, "card", cands, cards, labels)
}
pub fn accepted(g: &Game, act: &Act, ok: bool, paid: bool) {
    if crate::coop_eval::active() { return; }
    if crate::pressure::active() { if ok { crate::pressure::accepted(g, act, paid); } return; }
    send(&json!({"event":"accepted","round":g.round,"type":act.kind(),"ok":ok,"paid":paid}));
}

pub fn fill_deployment(g: &mut Game) {
    if crate::coop_eval::active() { return; }
    if crate::pressure::active() { return; }
    let funds = g.funds;
    let mut bench: Vec<_> = g.hand.iter().flatten()
        .filter(|piece| piece.kind == Kind::Chess).map(|piece| piece.uid).collect();
    let capacity = g.deploy_cap();
    let fielded = g.deploy_count();
    let vacancies = (capacity - fielded).max(0) as usize;
    let bench_count = bench.len();
    let missing = vacancies.min(bench_count);
    let mut deployed = Vec::new();
    if missing > 0 && FILL_DEPLOYMENT.with(Cell::get) {
        let mut rng = crate::rng::Rng::new(crate::rng::derive_seed(g.seed, &format!("training-auto-field:{}", g.round)));
        rng.shuffle(&mut bench);
        for uid in bench {
            if deployed.len() >= missing || g.deploy_count() >= g.deploy_cap() { break; }
            if g.apply_cand(&Act::Field(uid)) { deployed.push(uid); }
        }
    }
    send(&json!({"event":"roster","round":g.round,"fielded":fielded,"capacity":capacity,
        "vacancies":vacancies,"bench":bench_count,"missing":missing,"funds":funds,"deployed":deployed,
        "fieldedAfterFill":g.deploy_count()}));
}

pub fn boss_hp(g: &Game, boss: &str, default: f64) -> f64 {
    if let Some(n) = crate::coop_eval::seat_count() { return crate::pressure::boss_hp(g, boss, default, n); }
    if !g.d.is_solo() { return crate::pressure::boss_hp(g, boss, default, 4); }
    if !enabled() { return default; }
    let cfg = g.d.mode.get("bossHpScale").filter(|v| v.is_object()).unwrap_or(&g.d.config["bossHpScale"]);
    let share = cfg["solo"].as_f64().unwrap_or(1.0);
    g.d.rec("bosses",boss).and_then(|row| row["bloodByMode"][&g.d.mode_id].as_f64())
        .map(|hp| (hp*share).round().max(1.0)).map_or_else(|| crate::realfix::pool_extra(default,1).unwrap_or(default), |hp| crate::realfix::pool_extra(hp,1).unwrap_or(hp))
}

pub fn commands(g: &mut Game) {
    while let Some(draft) = g.command_drafts.first().cloned() {
        let cards = draft["cards"].as_array().expect("command draft cards");
        if cards.is_empty() { g.command_drafts.remove(0); continue; }
        let options: Vec<_> = cards.iter().map(|card| json!({"type":"command",
            "reward":{"id":card,"kind":"command"},"args":[0,0,0,0],"numbers":[]})).collect();
        let automatic = crate::pressure::active() || crate::coop_eval::active();
        let idx = if automatic { 0 } else { selected(&ask(json!({"event":"decision","phase":"command","state":state(g),"options":options})),cards.len()) };
        let effect = cards[idx].as_str().expect("command effect").to_owned();
        let cost = g.d.file("bands").and_then(Value::as_object).and_then(|bands| bands.values()
            .filter_map(|band| band["skills"].as_array()).flatten()
            .find(|skill| skill["effectId"].as_str() == Some(effect.as_str())))
            .map(|skill| crate::jsv::to_number(skill.get("cost"))).expect("drafted command");
        let cmd = g.command.as_mut().expect("player command state");
        cmd.current_effect_id = Some(effect.clone());
        cmd.swapped = true;
        cmd.records.retain(|record| record.effect_id != effect);
        cmd.records.push(crate::game::CommandRecord { effect_id:effect,current_cost:cost,
            used:0,round:g.round,ready_round:0,total_used:0 });
        g.command_drafts.remove(0);
        g.sync_command();
        g.recompute();
        if !automatic { send(&json!({"event":"accepted","round":g.round,"type":"command","ok":true,"paid":false})); }
    }
}

fn decode_plan(g: &mut Game, value: &Value) -> Plan {
    let input = value.as_array().expect("layout array");
    let expected = g.board.v.iter().filter(|(_, p)| p.kind == Kind::Chess).count();
    assert_eq!(input.len(), expected, "layout must keep the selected roster");
    let mut tiles = HashSet::new();
    let mut pieces = HashSet::new();
    input.iter().map(|row| {
        let uid = row[0].as_u64().expect("layout uid") as u32;
        let r = row[1].as_i64().expect("layout row") as i32;
        let c = row[2].as_i64().expect("layout col") as i32;
        let dir = Dir::parse(row[3].as_str().expect("layout direction")).expect("known direction");
        let piece = g.board.v.iter().find(|(_, p)| p.uid == uid && p.kind == Kind::Chess)
            .map(|(_, p)| p.clone()).expect("selected roster piece");
        assert!(pieces.insert(uid) && tiles.insert((r, c)), "duplicate unit or tile");
        assert!(!g.board.get((r,c)).is_some_and(|p| p.kind == Kind::Token), "summon occupies tile");
        assert!(g.legal(&piece, r, c, None), "illegal tile for selected piece");
        (uid, (r,c), dir)
    }).collect()
}

fn panels(g: &mut Game, plan: &Plan) -> Value {
    let sim = env::sim_ctx();
    let hidden = Some(g.round) == g.d.hidden_round();
    let boss = g.round == g.d.boss_round() || hidden;
    let mut spec = if boss {
        let id = if hidden { g.setup.hidden_boss_id.as_deref() } else { g.boss_id.as_deref() };
        let wave = teach::boss_wave(g.d,&g.setup,g.round,id.unwrap_or_default());
        teach::boss_candidate_opts(g,&sim,&wave,plan,hidden)
    } else {
        let wave = teach::normal_wave(g.d,&g.setup,g.round);
        teach::normal_opts(g,&sim.seat,&wave,plan,1)
    };
    spec["spawns"] = json!([]);
    spec["routes"] = json!([]);
    spec["enemyOverrides"] = json!({});
    let mut battle = crate::sim::Battle::new(sim.data.clone(),&spec,1,"r:ai_0");
    let mut out = serde_json::Map::new();
    for unit in &mut battle.units {
        if unit.kind != crate::sim::unit::Kind::Op { continue; }
        if let Some(uid) = unit.uid {
            let s = unit.s();
            out.insert(uid.to_string(),json!({"maxHp":s.max_hp,"atk":s.atk,"def":s.def,"res":s.res,
                "interval":s.interval,"block":s.block_cnt,"spRecovery":s.sp_recovery}));
        }
    }
    Value::Object(out)
}

pub fn placement(g: &mut Game, _: &Shared, seed: u32) {
    if crate::coop_eval::active() { crate::pressure::layout(g); return; }
    if crate::pressure::active() { crate::pressure::layout(g); return; }
    if PHASE.with(Cell::get) == 0 { return; }
    let pieces = g.board.v.iter().filter(|(_, p)| p.kind == Kind::Chess).map(|(at,p)| (*at,p.clone())).collect::<Vec<_>>();
    if pieces.is_empty() { return; }
    let map = g.deploy_map_now().into_iter()
        .filter(|(k,_)| !g.board.get(*k).is_some_and(|q| q.kind == Kind::Token)).collect::<Vec<_>>();
    let legal: Vec<_> = pieces.iter().map(|(_,p)| json!([p.uid, map.iter()
        .filter_map(|(k,_)| if g.legal(p,k.0,k.1,None) { Some(*k) } else { None }).collect::<Vec<_>>()])).collect();
    let baseline = pieces.iter().map(|(k,p)| json!([p.uid,k.0,k.1,p.dir.unwrap_or(Dir::Right).as_str()])).collect::<Vec<_>>();
    let baseline_plan: Plan = pieces.iter().map(|(k,p)| (p.uid,*k,p.dir.unwrap_or(Dir::Right))).collect();
    let mut current = state(g);
    current["panels"] = panels(&mut g.clone(),&baseline_plan);
    let labels = wolf_teacher::layouts(g).map(|entries| entries.iter().map(|(plan, score)| {
        let positions = plan.iter().map(|(uid,(r,c),dir)| json!([uid,r,c,dir.as_str()])).collect::<Vec<_>>();
        json!({"plan":positions,"score":score,"panels":panels(&mut g.clone(),plan)})
    }).collect::<Vec<_>>());
    let mut reply = ask(json!({"event":"placement","state":current,"legal":legal,"baseline":baseline,"teacherLayouts":labels}));
    if let Some(candidates) = reply["preview"].as_array() {
        assert!(!candidates.is_empty() && candidates.len() <= 32);
        let features: Vec<_> = candidates.iter().map(|candidate| {
            let plan = decode_plan(g,candidate);
            panels(&mut g.clone(),&plan)
        }).collect();
        reply = ask(json!({"event":"previewed","panels":features}));
    }
    if let Some(candidates) = reply["measure"].as_array() {
        assert!(!candidates.is_empty() && candidates.len() <= 32);
        let hidden = Some(g.round) == g.d.hidden_round();
        let boss = g.round == g.d.boss_round() || hidden;
        let wave = if boss {
            let id = if hidden { g.setup.hidden_boss_id.as_deref() } else { g.boss_id.as_deref() };
            teach::boss_wave(g.d,&g.setup,g.round,id.unwrap_or_default())
        } else { teach::normal_wave(g.d,&g.setup,g.round) };
        let seeds = [crate::rng::derive_seed(seed, &format!("training-layout:{}",g.round))];
        let sim = env::sim_ctx();
        let mut teacher = Teacher::new(TeachCfg::from_env(), false);
        let mut candidate_panels = Vec::new();
        let values: Vec<_> = candidates.iter().map(|candidate| {
            let plan = decode_plan(g,candidate);
            candidate_panels.push(panels(&mut g.clone(),&plan));
            if boss {
                teacher.eval_boss(&mut g.clone(),&sim,&wave,&plan,&seeds,hidden).map(|r| {
                    let x = r.res[0];
                    x[1] * 2.0 + x[0]
                })
            } else {
                let r = teacher.eval_normal(&mut g.clone(),&sim,&wave,&plan,&seeds);
                let x = r.res[0];
                Some(-x[0] + 0.05 * (x[2] + x[4] + r.pos))
            }
        }).collect();
        reply = ask(json!({"event":"measured","scores":values,"panels":candidate_panels}));
    }
    if let Some(layout) = reply.get("layout") {
        let plan = decode_plan(g, layout);
        let mut board = teach::plan_board(g,&plan);
        for &(at,ref p) in &g.board.v { if p.kind == Kind::Token { board.set(at,p.clone()); } }
        g.board = board;
        g.recompute();
    }
}

pub struct RoundStart { life:f64, pub(crate) layers:Value }

pub fn round_start(g: &Game) -> RoundStart {
    let (mut battle,mut economy) = (0.0,0.0);
    for (i,b) in g.bonds.iter().enumerate() {
        if let Some(s) = b.as_ref().filter(|v| v.active) {
            let rec = g.d.bond(i as u8);
            if rec.no_stack { continue; }
            if rec.raw["activeType"].as_str() == Some("BATTLE") { battle += s.layers; } else { economy += s.layers; }
        }
    }
    // Permanent counters survive benching. Never include temporary combat stacks.
    let mut permanent = serde_json::Map::new();
    for &(id, count) in &g.layers {
        let rec = g.d.bond(id);
        if !rec.no_stack && count > 0.0 { permanent.insert(rec.id.clone(), json!(count)); }
    }
    let active: Vec<_> = g.bonds.iter().enumerate()
        .filter(|(_, s)| s.as_ref().is_some_and(|b| b.active))
        .map(|(i, _)| &g.d.bond(i as u8).id).collect();
    RoundStart { life:g.lp, layers:json!({"battle":battle,"economy":economy,"permanent":permanent,"active":active}) }
}
pub fn normal_result(g: &Game,before:RoundStart,pp:&Value) {
    let main_leaks = crate::pressure::main_leaks(pp);
    round_result(json!({"round":g.round,"phase":"normal","lpLost":(before.life-g.lp).max(0.0),
        "activeLayersByUse":before.layers,"roundEndLayers":round_start(g).layers,"mainLeaks":main_leaks,"mainKills":pp["killed"].as_u64().expect("missing counted kills"),"remainingLife":g.lp}));
}
pub fn final_result(g: &Game,before:RoundStart,hidden:bool,out:&crate::teach::FinalOut,team_lp:f64) {
    let (pool, won) = (out.pool, out.victory);
    let seconds = out.elapsed_real;
    let remaining_time = if won && out.lt > 0.0 { (1.0 - seconds / out.lt).clamp(0.0, 1.0) } else { 0.0 };
    let damage_hp = if pool.1 > 0.0 { (pool.1-pool.0).clamp(0.0,pool.1) } else { 0.0 };
    let mut row = json!({"round":g.round,"phase":if hidden {"hidden"} else {"boss"},
        "damageByUid":out.pp["damageByUid"],"damageHp":damage_hp,"poolMaxHp":pool.1,"battleSeconds":seconds,
        "countdownSeconds":out.lt,"remainingTimeFraction":remaining_time,"roundEndLayers":round_start(g).layers,
        "damageFraction":if pool.1 > 0.0 { (1.0-pool.0/pool.1).clamp(0.0,1.0) } else {0.0},
        "won":won,"remainingLife":team_lp});
    if hidden { row["coreActiveAtBattle"] = before.layers["active"].clone(); }
    if !hidden {
        row["activeLayersByUse"] = before.layers;
        row["qualification"] = json!({"activeLayers":g.hidden_layer_sum,"remainingLife":team_lp});
    }
    round_result(row);
}
fn round_result(row:Value) {
    if crate::coop_eval::active() { return; }
    if crate::pressure::active() { crate::pressure::report(row); return; }
    send(&json!({"event":"round","result":row}));
    ROUNDS.with(|v|v.borrow_mut().push(row));
}

pub fn serve() {
    ON.with(|flag|flag.set(true));
    let teacher = std::env::var("WOLF_TEACHER_MODEL").ok();
    let sh = Shared::load(teacher.as_deref());
    let cfg = Cfg {
        greedy:false,phi:0.0,no_hunt:true,hard_ban:0.0,salt:0.0,trace:false,
        teach:None,teach_battles:false,real:true,real_scale:1.0,real_tb:false,
        pick:None,gen:None,l14:false,diy:true,band:env::DEFAULT_BAND.into(),
    };
    send(&json!({"event":"ready","mode":sh.d.mode_id,"bossRound":sh.d.boss_round(),"hiddenRound":sh.d.hidden_round()}));
    while let Some(req) = read() {
        if req["command"] == "close" { return; }
        assert_eq!(req["command"],"game");
        let seed = req["seed"].as_u64().expect("game seed") as u32;
        PHASE.with(|p|p.set(req["placement"].as_u64().unwrap_or(0) as u8));
        FILL_DEPLOYMENT.with(|f| f.set(req["fillDeployment"].as_bool().unwrap_or(false)));
        ROUNDS.with(|v|v.borrow_mut().clear());
        let out = env::run_game(&sh,&cfg,seed,None);
        let real:Value = serde_json::from_str(out.real.as_deref().expect("real battle result")).unwrap();
        let rounds = ROUNDS.with(|v|std::mem::take(&mut *v.borrow_mut()));
        send(&json!({"event":"done","seed":seed,"error":out.err,"real":real,"rounds":out.rounds,
            "initialLife":sh.d.start_lp(env::DEFAULT_BAND),"history":rounds,"opening":out.diy}));
    }
}

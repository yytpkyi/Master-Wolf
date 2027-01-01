use crate::data::Data;
use crate::econ::{cands::{Cand, Ctx}, encode::St, score::ScoreOut};
use crate::env::{self, Shared};
use crate::game::Game;
use crate::pool::SharedPool;
use crate::rng::{derive_seed, Rng};
use crate::sim::{boss::BossPool, hooks::Owner, Battle, TICK};
use crate::teach::{FinalOut, SimCtx};
use crate::training_bridge::{read, send, wolf_teacher};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::mpsc::{self, Sender};

type Reply = (Value, f64, bool, f64, f64, usize, f64, f64, f64);
enum Event {
    Start(usize, i64, SharedPool, Sender<(SharedPool, usize)>),
    Fight(usize, SharedPool, Value, f64, f64, Sender<Reply>),
    Settled(usize, SharedPool, bool, Sender<()>),
    End(usize, Option<String>),
}

struct Seat { id: usize, count: usize, open_core: bool, stopped: bool, send: Sender<Event> }
thread_local! {
    static SEAT: RefCell<Option<Seat>> = const { RefCell::new(None) };
}

pub fn active() -> bool { SEAT.with(|s| s.borrow().is_some()) }
pub fn seat_count() -> Option<usize> { SEAT.with(|s| s.borrow().as_ref().map(|s| s.count)) }
pub fn solo_field() -> bool { seat_count().unwrap_or(1) == 1 }

pub fn choose(g: &mut Game, sh: &Shared, ctx: &Ctx, st: &St, phase: &str, cands: &[Cand], last: Option<&ScoreOut>) -> usize {
    if cands.len() < 2 { return 0; }
    let scores = wolf_teacher::logits(g, sh, ctx, st, phase, cands, last).expect("missing seat model");
    (1..scores.len()).fold(0, |a, i| if scores[i] > scores[a] { i } else { a })
}

pub fn start(g: &mut Game) {
    SEAT.with(|s| {
        let mut state = s.borrow_mut();
        let Some(s) = state.as_mut() else { return; };
        let (tx, rx) = mpsc::channel();
        s.send.send(Event::Start(s.id, g.round, g.pool.clone(), tx)).unwrap();
        let (pool, count) = rx.recv().expect("evaluation start");
        g.pool = pool;
        s.count = count;
        if g.round == 1 {
            let salted = |name: &str| Rng::new(derive_seed(g.seed, &format!("coop:{name}:{}", s.id)));
            g.rng_shop = salted("shop");
            g.rng_draft = salted("draft");
        }
    });
}

fn fight(g: &Game, spec: Value) -> Reply {
    SEAT.with(|state| {
        let mut state = state.borrow_mut();
        let s = state.as_mut().unwrap();
        let (tx, rx) = mpsc::channel();
        s.send.send(Event::Fight(s.id, g.pool.clone(), spec, g.lp, g.hidden_layer_sum, tx)).unwrap();
        let reply = rx.recv().expect("evaluation fight");
        s.open_core = reply.2;
        reply
    })
}

pub fn normal(g: &Game, spec: Value) -> Value { fight(g, spec).0 }

pub fn final_field(g: &Game, spec: Value, team_lp: &mut f64) -> FinalOut {
    let (pp, life, _, hp, max, ticks, elapsed_real, lt, scale) = fight(g, spec.clone());
    *team_lp = life;
    FinalOut { victory: hp <= 0.0, pp, reason: Some(if hp <= 0.0 { "cleared" } else { "forced" }.into()),
               elapsed_real, ticks, spec, bseed: 0, tally: vec![], lt, scale, pool: (hp, max) }
}

pub fn settled(g: &Game, fallback: bool) -> bool {
    SEAT.with(|state| {
        let mut state = state.borrow_mut();
        let Some(s) = state.as_mut() else { return fallback; };
        let going = if g.round == g.d.boss_round() { s.open_core }
            else if Some(g.round) == g.d.hidden_round() { false } else { g.alive };
        s.stopped = !going;
        let (tx, rx) = mpsc::channel();
        s.send.send(Event::Settled(s.id, g.pool.clone(), going, tx)).unwrap();
        rx.recv().expect("evaluation settlement");
        going
    })
}

struct Field { id: usize, spec: Value, lp: f64, layers: f64, reply: Sender<Reply>, pool: SharedPool }

fn run(mut battle: Battle) -> Value {
    for _ in 0..((3700.0 / TICK).ceil() as usize) {
        if battle.finished { break; }
        battle.step();
    }
    if !battle.finished { battle.force_end("timeout"); }
    battle.result.take().unwrap()
}

fn leaks(row: &Value) -> impl Iterator<Item = &Value> {
    row["leaked"].as_array().into_iter().flatten().filter(|l| l.is_object() && l["counted"] != false)
}

fn pid(seat: usize) -> String { format!("ai_{seat}") }

fn normal_round(d: &Data, sim: &SimCtx, seed: u32, round: i64, fields: &[Field]) -> (Vec<Reply>, Value) {
    let mut results: Vec<_> = fields.iter().map(|f| run(Battle::new(sim.data.clone(), &f.spec,
        derive_seed(seed, &format!("n:{round}:{}", f.id)), &format!("n:ai_{}", f.id)))["perPlayer"]["ai_0"].clone()).collect();
    let original: Vec<usize> = results.iter().map(|pp| leaks(pp).count()).collect();
    let mut helpers: Vec<_> = (0..fields.len()).filter(|&i| original[i] == 0 && results[i]["perfect"] == true).collect();
    let helper_metrics = |i: usize| {
        let on = fields[i].spec["players"][0]["units"].as_array().map(|a|
            a.iter().filter(|u| u["kind"] == "chess").count()).unwrap_or(0);
        let bonds = fields[i].spec["players"][0]["bonds"].as_object();
        let active = bonds.is_some_and(|b| b.values().any(|v| v["active"] == true));
        let layers: f64 = bonds.into_iter().flat_map(|b| b.values()).filter(|v| v["active"] == true)
            .filter_map(|v| v["layers"].as_f64()).sum();
        let standing = results[i]["unitsEnd"].as_array().map(|a| a.iter().filter(|u| u["alive"] == true).count()).unwrap_or(0);
        (std::cmp::Reverse(on), std::cmp::Reverse(active), std::cmp::Reverse(layers as i64),
         std::cmp::Reverse(standing), fields[i].id)
    };
    helpers.sort_by_key(|&i| { let (on, active, _, standing, id) = helper_metrics(i); (on, active, standing, id) });
    helpers.truncate(d.config["unite"]["maxHelpers"].as_u64().unwrap_or(2) as usize);
    helpers.sort_by_key(|&i| helper_metrics(i));
    let mut rescued = [0usize; 4];
    if original.iter().any(|&n| n > 0) && !helpers.is_empty() {
        let slot = helpers.len().to_string();
        let id = d.config["unite"]["templates"][&slot].as_str().expect("multiplayer unite template");
        let tpl = d.rec("waves", id).expect("multiplayer unite wave");
        let routes = &tpl["routes"];
        let mut leaked = Vec::new();
        let mut held = [0usize; 4];
        for (i, pp) in results.iter().enumerate() {
            for entry in leaks(pp) {
                let mut entry = entry.clone();
                entry["sourcePlayerId"] = json!(pid(fields[i].id));
                leaked.push(entry);
            }
        }
        let spawns = crate::pressure::unite_spawns(d, tpl, &leaked);
        for spawn in &spawns {
            let owner: usize = spawn["sourcePlayerId"].as_str().unwrap().trim_start_matches("ai_").parse().unwrap();
            held[owner] += 1;
        }
        if !spawns.is_empty() {
            let players: Vec<_> = helpers.iter().enumerate().map(|(j, &i)| {
                let mut input = fields[i].spec["players"][0].clone();
                input["playerId"] = json!(pid(fields[i].id));
                input["seat"] = json!(fields[i].id);
                input["colOffset"] = json!(if helpers.len() > 1 && j == 0 { 8 } else { 0 });
                crate::pressure::carry_unite_state(&mut input, &results[i]);
                input
            }).collect();
            let s = derive_seed(seed, &format!("u:{round}"));
            let mut flags = fields[0].spec["flags"].clone();
            flags["layerGainsEnabled"] = json!(false);
            let spec = json!({"seed":s,"fieldId":"u","kind":"unite","modeId":d.mode_id,"round":round,
                "stageId":fields[0].spec["stageId"],"rect":{"r0":9,"r1":12,"c0":0,"c1":20},
                "spawns":spawns,"routes":routes,"waveId":id,
                "timeLimit":fields[0].spec["timeLimit"],"enemyOverrides":fields[0].spec["enemyOverrides"],
                "players":players,"flags":flags});
            let mut battle = Battle::new(sim.data.clone(), &spec, s, "u");
            let kills = Rc::new(Cell::new([0usize; 4]));
            let tally = kills.clone();
            battle.on("death", Rc::new(move |b, e| {
                let Some(unit) = e.unit.map(|i| &b.units[i]) else { return; };
                if !unit.in_total || unit.unite_runtime || e.reason.as_deref() != Some("killed") { return; }
                let seat = e.killer.and_then(|i| b.units[i].owner_id.as_deref())
                    .and_then(|s| s.strip_prefix("ai_")).and_then(|s| s.parse::<usize>().ok());
                if let Some(i) = seat.filter(|&i| i < 4) {
                    let mut counts = tally.get();
                    counts[i] += 1;
                    tally.set(counts);
                }
            }), -1000.0, Owner::Tag("coop-rescue".into()), false);
            let finish = run(battle);
            rescued = kills.get();
            let mut remaining = [0usize; 4];
            if let Some(players) = finish["perPlayer"].as_object() {
                for value in players.values() {
                    for l in leaks(value).filter(|l| l["uniteRuntime"] != true) {
                        if let Some(src) = l["sourcePlayerId"].as_str().and_then(|x| x.trim_start_matches("ai_").parse::<usize>().ok()) {
                            remaining[src] += 1;
                        }
                    }
                }
            }
            for l in finish["unspawned"].as_array().into_iter().flatten() {
                if let Some(src) = l["sourcePlayerId"].as_str().and_then(|x| x.trim_start_matches("ai_").parse::<usize>().ok()) {
                    remaining[src] += 1;
                }
            }
            for (i, pp) in results.iter_mut().enumerate() {
                let src = fields[i].id;
                let count = original[i] - held[src] + remaining[src].min(held[src]);
                let mut kept: Vec<_> = leaks(pp).take(count).cloned().collect();
                kept.extend(pp["leaked"].as_array().into_iter().flatten().filter(|l| l["counted"] == false).cloned());
                pp["leaked"] = json!(kept);
            }
        }
    }
    let detail: Vec<_> = fields.iter().enumerate().map(|(i, f)| json!({"seat":f.id,
        "originalLeaks":original[i],"unresolvedLeaks":leaks(&results[i]).count(),"rescueKills":rescued[f.id],
        "participatedInRescue":helpers.contains(&i) && original.iter().any(|&n| n > 0)})).collect();
    (results.into_iter().map(|r| (r, 0.0, false, 0.0, 0.0, 0, 0.0, 0.0, 1.0)).collect(),
     json!({"round":round,"phase":"normal","seats":detail}))
}

fn final_round(d: &Data, sim: &SimCtx, seed: u32, round: i64, fields: &[Field], team_lp: f64) -> (Vec<Reply>, Value, f64) {
    let hidden = Some(round) == d.hidden_round();
    let salt = if hidden { format!("boss-pairs:{round}") } else { "boss-pairs".into() };
    let mut order: Vec<_> = (0..fields.len()).collect();
    order.sort_by_key(|&i| fields[i].id);
    Rng::new(derive_seed(seed, &salt)).shuffle(&mut order);
    let max_hp = fields[0].spec["boss"]["poolMax"].as_f64().expect("missing leader HP");
    let life = Rc::new(Cell::new(team_lp));
    let mut battles = Vec::new();
    for (i, pair) in order.chunks(2).enumerate() {
        let mut spec = fields[pair[0]].spec.clone();
        let name = format!("b{}", i + 1);
        let bseed = derive_seed(seed, &format!("{name}:{round}"));
        let players: Vec<_> = pair.iter().enumerate().map(|(j, &p)| {
            let f = &fields[p];
            let mut player = f.spec["players"][0].clone();
            player["playerId"] = json!(pid(f.id));
            player["seat"] = json!(f.id);
            if j == 1 { player["side"] = json!("R"); player["colOffset"] = json!(8); }
            player["lpForBoss"] = json!(team_lp);
            player
        }).collect();
        spec["players"] = json!(players);
        spec["seed"] = json!(bseed);
        spec["fieldId"] = json!(name);
        let mut b = Battle::with_pool(sim.data.clone(), &spec, bseed, &name, Some(BossPool::shared(max_hp)));
        for event in ["enemyLeak", "lpLoss"] {
            let life = life.clone();
            b.on(event, Rc::new(move |b, c| {
                let loss = if let Some(e) = c.enemy { b.units[e].lpr } else { c.amount };
                if loss.is_finite() && loss > 0.0 { life.set((life.get() - loss).max(0.0)); }
            }), -1000.0, Owner::Tag("coop".into()), false);
        }
        battles.push(b);
    }
    let rules = &sim.data.raw["game"]["bossRules"];
    let delay = rules["levelTime"][round.to_string()].as_f64().filter(|&v| v > 0.0)
        .or_else(|| rules["overtimeAfterReal"].as_f64()).unwrap_or(120.0);
    let scale = crate::teach::boss_time_scale(rules);
    let drain = rules["overtimeDrainReal"].as_f64().unwrap_or(1.0);
    let dt = battles[0].dt;
    let mut hp = max_hp;
    let mut ticks = 0;
    let mut applied = 0.0;
    while ticks < (3700.0 / dt).ceil() as usize && hp > 0.0 && life.get() > 0.0 {
        ticks += 1;
        for b in &mut battles {
            b.shared_boss = Some(BossPool::Shared{max_hp, hp});
            b.step();
            hp = b.shared_boss.as_ref().unwrap().hp();
            if hp <= 0.0 || life.get() <= 0.0 { break; }
        }
        let due = (ticks as f64 * dt / scale - delay).floor().max(0.0) * drain;
        if due > applied { life.set((life.get() - due + applied).max(0.0)); applied = due; }
    }
    let mut per = serde_json::Map::new();
    for b in &mut battles {
        b.shared_boss = Some(BossPool::Shared{max_hp, hp});
        if hp <= 0.0 { b.boss_sync(); }
        if !b.finished { b.force_end("forced"); }
        for (id, value) in b.result.as_ref().unwrap()["perPlayer"].as_object().unwrap() {
            per.insert(id.clone(), value.clone());
        }
    }
    let layer_total: f64 = fields.iter().map(|f| f.layers).sum::<f64>() + per.values().flat_map(|pp|
        pp["layerGains"].as_object().into_iter().flat_map(|o| o.values())).filter_map(Value::as_f64).sum::<f64>();
    let core = &d.config["hiddenCore"];
    let open = !hidden && hp <= 0.0 && d.hidden_round().is_some() &&
        core["difficulties"].as_array().is_some_and(|a| a.contains(&d.mode["difficulty"])) &&
        layer_total > core["multi"].as_f64().unwrap_or(1200.0) &&
        life.get() > core["minTeamLpExclusive"].as_f64().unwrap_or(1.0);
    let mut rows = Vec::new();
    let replies = fields.iter().map(|f| {
        let pp = per.remove(&pid(f.id)).unwrap_or(Value::Null);
        let damage = pp["bossDamage"].as_f64().unwrap_or(0.0);
        let thresholds: Vec<_> = [0.2, 0.5, 0.8].into_iter().filter(|v| damage / max_hp >= *v).collect();
        rows.push(json!({"seat":f.id,"damage":damage,"broadcastThresholds":thresholds}));
        (pp, life.get(), open, hp, max_hp, ticks, ticks as f64 * dt / scale, delay, scale)
    }).collect();
    (replies, json!({"round":round,"phase":if hidden {"hidden"} else {"boss"},"won":hp <= 0.0,
        "bossHp":max_hp,"remainingHp":hp,"teamLife":life.get(),"seconds":ticks as f64 * dt / scale,
        "openCore":open,"layers":layer_total,"seats":rows,"pairs":order.chunks(2).map(|p|
        p.iter().map(|&i| fields[i].id).collect::<Vec<_>>()).collect::<Vec<_>>()}), life.get())
}

fn match_game(sh: &Shared, tested: &Shared, sim: &SimCtx, seed: u32, test_seat: usize) -> Value {
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for id in 0..4 {
            let send = tx.clone();
            let model = if id == test_seat { tested } else { sh };
            scope.spawn(move || {
                crate::training_bridge::enable();
                SEAT.with(|s| *s.borrow_mut() = Some(Seat{id, count: 4, open_core: false, stopped: false, send: send.clone()}));
                // Notify the coordinator even if an upstream content handler panics.
                let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    env::run_game(model, &crate::pressure::config(), seed, None).err
                })).unwrap_or_else(|_| Some("Rust seat simulation panicked".into()));
                let stopped = SEAT.with(|s| s.borrow_mut().take().unwrap().stopped);
                if !stopped || error.is_some() { let _ = send.send(Event::End(id, error)); }
            });
        }
        drop(tx);
        let mut active = vec![0, 1, 2, 3];
        let mut pool = None;
        let mut rounds = Vec::new();
        let mut team = 0.0;
        let state = (|| -> Result<(), String> {
            while !active.is_empty() {
                let mut starts = std::collections::BTreeMap::new();
                let mut round = 0;
                for _ in 0..active.len() {
                    match rx.recv().map_err(|e| e.to_string())? {
                        Event::Start(id, r, local, reply) => { starts.insert(id, reply); pool.get_or_insert(local); round = r; }
                        Event::End(id, err) => return Err(format!("seat {id} ended early: {err:?}")),
                        _ => return Err("unexpected round start".into()),
                    }
                }
                let n = active.len();
                let mut order = active.clone();
                order.rotate_left((round as usize - 1) % n);
                let mut fields = Vec::new();
                for id in order {
                    starts.remove(&id).unwrap().send((pool.clone().unwrap(), n)).map_err(|e| e.to_string())?;
                    let Event::Fight(seat, current, spec, lp, layers, reply) = rx.recv().map_err(|e| e.to_string())?
                        else { return Err(format!("seat {id} did not reach battle")); };
                    if seat != id { return Err("unexpected prep order".into()); }
                    pool = Some(current.clone());
                    fields.push(Field{id, spec, lp, layers, reply, pool:current});
                }
                fields.sort_by_key(|f| f.id);
                let (replies, row) = if round == sh.d.boss_round() || Some(round) == sh.d.hidden_round() {
                    if round == sh.d.boss_round() { team = fields.iter().map(|f| f.lp.max(0.0)).sum(); }
                    let (replies, row, lp) = final_round(&sh.d, sim, seed, round, &fields, team);
                    team = lp;
                    (replies, row)
                } else { normal_round(&sh.d, sim, seed, round, &fields) };
                rounds.push(row);
                for (f, reply) in fields.iter().zip(replies) { f.reply.send(reply).map_err(|e| e.to_string())?; }
                let mut changes = Vec::new();
                for _ in 0..n {
                    match rx.recv().map_err(|e| e.to_string())? {
                        Event::Settled(id, after, going, ack) => changes.push((id, after, going, ack)),
                        Event::End(id, err) => return Err(format!("seat {id}: {err:?}")),
                        _ => return Err("unexpected settlement message".into()),
                    }
                }
                changes.sort_by_key(|(id, _, _, _)| *id);
                let shared = pool.as_mut().unwrap();
                let mut acks = Vec::new();
                for (id, after, going, ack) in changes {
                    let before = &fields.iter().find(|f| f.id == id).unwrap().pool;
                    for c in after.order {
                        let delta = after.entries[c as usize].unwrap().left - before.entries[c as usize].unwrap().left;
                        if delta < 0 { shared.take(c, -delta as f64, true); }
                        else if delta > 0 { shared.give(c, delta as f64); }
                    }
                    if !going { active.retain(|&s| s != id); }
                    acks.push(ack);
                }
                for ack in acks { ack.send(()).map_err(|e| e.to_string())?; }
            }
            Ok(())
        })();
        drop(rx);
        json!({"seed":seed,"testSeat":test_seat,"rounds":rounds,"error":state.err()})
    })
}

pub fn serve() {
    let base = std::env::var("COOP_BASE_MODEL").expect("COOP_BASE_MODEL");
    let test = std::env::var("COOP_TEST_MODEL").ok();
    let sh = Shared::load(Some(&base));
    let other = test.as_deref().map(|p| Shared::load(Some(p)));
    let sim = SimCtx::load(&std::env::var("SH_SIMDATA").expect("SH_SIMDATA"));
    assert!(!sh.d.is_solo(), "cooperative evaluation requires a multiplayer mode");
    send(&json!({"event":"ready","mode":sh.d.mode_id,"seats":4}));
    while let Some(req) = read() {
        if req["command"] == "close" { break; }
        assert_eq!(req["command"], "game");
        let seed = req["seed"].as_u64().expect("seed") as u32;
        let seat = req["seat"].as_u64().unwrap_or(0) as usize;
        assert!(seat < 4);
        let tested = if req["baseline"] == true { &sh } else { other.as_ref().unwrap_or(&sh) };
        send(&match_game(&sh, tested, &sim, seed, seat));
    }
}

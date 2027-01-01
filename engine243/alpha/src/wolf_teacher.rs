use crate::econ::attn::{forward_toks, AttnWork};
use crate::econ::cands::{Cand, Ctx};
use crate::econ::encode::St;
use crate::econ::score::ScoreOut;
use crate::env::Shared;
use crate::game::{Dir, Game, Kind};
use crate::teach::{self, Plan};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::sync::OnceLock;

thread_local! {
    static WORK: RefCell<AttnWork> = RefCell::new(AttnWork::default());
}

pub fn logits(
    game: &mut Game,
    shared: &Shared,
    context: &Ctx,
    stats: &St,
    phase: &str,
    candidates: &[Cand],
    last: Option<&ScoreOut>,
) -> Option<Vec<f32>> {
    let teacher = shared.attn.as_ref()?;
    if candidates.len() == 1 {
        return Some(vec![0.0]);
    }
    let score = last.map(|s| (s.total, s.dmg, s.surv, s.pen));
    let tokens = game.tokens(&shared.tabs, context, stats, phase, score, candidates);
    Some(WORK.with(|work| forward_toks(teacher, &mut work.borrow_mut(), &tokens, candidates).0))
}

fn chess_plan(game: &mut Game, entries: &[Value]) -> Option<Plan> {
    if teach::gen_check(game, entries).is_some() {
        return None;
    }
    let mut chess = Vec::new();
    for entry in entries {
        let uid = entry[0].as_u64()? as u32;
        let (r, c) = entry[1].as_str()?.split_once(',')?;
        let tile = (r.parse().ok()?, c.parse().ok()?);
        let dir = Dir::parse(entry[2].as_str()?)?;
        let (previous, piece) = game.board.v.iter().find(|(_, p)| p.uid == uid)?;
        if piece.kind == Kind::Chess {
            if game.board.get(tile).is_some_and(|p| p.kind == Kind::Token) {
                return None;
            }
            chess.push((uid, tile, dir));
        } else if tile != *previous || dir != piece.dir.unwrap_or(Dir::Right) {
            // The student only controls operators. Other board pieces must stay put.
            return None;
        }
    }
    Some(chess)
}

pub fn layouts(game: &mut Game) -> Option<Vec<(Plan, f32)>> {
    static CONFIG: OnceLock<Option<(bool, usize)>> = OnceLock::new();
    let (rank, budget) = (*CONFIG.get_or_init(|| {
        let mode = std::env::var("WOLF_LAYOUT_MODE").ok()?;
        let rank = match mode.as_str() {
            "placement" => false,
            "ranker" => true,
            _ => panic!("Unknown WOLF_LAYOUT_MODE"),
        };
        let budget = std::env::var("WOLF_BUDGET").unwrap_or_else(|_| "8".into()).parse::<usize>().unwrap();
        assert!((2..=32).contains(&budget));
        Some((rank, budget))
    }))?;
    let gm = crate::gen::rs().expect("Missing Alpha Ark layout generator");
    let hidden = Some(game.round) == game.d.hidden_round();
    let boss = hidden || game.round == game.d.boss_round();
    let wave = if boss {
        let id = if hidden { &game.setup.hidden_boss_id } else { &game.boss_id };
        teach::boss_wave(game.d, &game.setup, game.round, id.as_deref().unwrap_or_default())
    } else {
        teach::normal_wave(game.d, &game.setup, game.round)
    };
    let state = teach::state_of(game, &wave, boss);
    let seed = crate::rng::derive_seed(game.seed, &format!("wolf-layout:{}", game.round));
    let forced_first = rank && crate::pressure::forced_first();
    let request = json!({"state":state, "forcedFirst":forced_first, "seed":seed, "mode":if rank {"a"} else {"b"},
                         "K":budget, "plans":rank});
    let reply = gm.respond(&request).expect("Alpha Ark layout inference");
    if !rank {
        let plans = if reply["src"] == "greedy" {
            chess_plan(game, reply["plan"].as_array()?).into_iter().map(|plan| (plan, 0.0)).collect()
        } else { Vec::new() };
        return Some(plans);
    }
    let mut plans = Vec::new();
    let mut native = Vec::new();
    for entries in reply["plans"].as_array().into_iter().flatten().filter_map(Value::as_array) {
        if let Some(plan) = chess_plan(game, entries) {
            plans.push(plan);
            native.push(entries.clone());
        }
        if !forced_first && plans.len() == budget { break; }
    }
    if plans.is_empty() {
        return Some(Vec::new());
    }
    let scorer = crate::gen::scorer().expect("Missing Alpha Ark layout scorer");
    let heads = scorer.heads(gm, &request["state"], &native).expect("Alpha Ark layout scores");
    Some(plans.into_iter().zip(heads).map(|(plan, (normal, leader))| {
        let score = if boss { scorer.objective_b(&leader) }
            else { scorer.objective(&normal, teach::prep_positional(game, &plan)) };
        (plan, score)
    }).collect())
}

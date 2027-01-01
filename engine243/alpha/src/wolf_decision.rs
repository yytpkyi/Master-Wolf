// Included into crate::pressure for all Wolf targets. Keep this independent of episode state.
pub(crate) const POLICY_ABI: &str = "wolf-v4";

pub(crate) fn prep_choices(g: &mut Game, sh: &Shared, ctx: &Ctx, ex: &cands::EnumExtra,
                           learned: bool, require_deployment: bool) -> (Vec<Cand>, bool) {
    // A unit moved to the bench may be returned to the field during this preparation.
    let extra = cands::EnumExtra { froze: ex.froze, fielded: ex.fielded, benched: &[], linked: ex.linked };
    let mut cands = g.wolf_econ(&sh.tabs, &sh.gains, ctx, &extra, learned);
    let mut can_field = false;
    cands.retain(|cand| {
        if learned && matches!(cand.act, Act::Link(..)) { return false; }
        // Wolf has no command-draft policy. Keep the shop slot and inventory
        // intact, including destroy for dice obtained from random rewards.
        if learned {
            let item = match cand.act {
                Act::Buy(i) => g.shop.slots.get(i).and_then(Option::as_ref)
                    .filter(|s| s.kind == Kind::Item).map(|s| s.id),
                Act::Equip(uid, ..) => g.piece(uid).map(|p| p.id),
                _ => None,
            };
            if item.is_some_and(|id| g.d.it(id).id == "chess_item_5_06_e_a") {
                return false;
            }
        }
        if let Act::Field(uid) = cand.act {
            let legal = g.prep_field_tile(uid).is_some();
            can_field |= legal;
            legal
        } else { true }
    });
    if require_deployment && can_field {
        cands.retain(|cand| cand.act != Act::End);
    }
    if learned { g.reserve_summons(&sh.tabs, ctx, &mut cands); }
    (cands, require_deployment && can_field)
}

pub(crate) fn policy_observation(g: &Game, sh: &Shared, tk: &crate::econ::tokens::Toks, cands: &[Cand]) -> Value {
    let mask = |bonds: Vec<BId>| bonds.iter().fold(0u32, |bits,b| {
        let key = g.d.bond(*b).id.as_str();
        bits | cands::BONDS.iter().position(|x| *x == key).map_or(0,|i| 1u32 << i)
    });
    let ids: Vec<_> = cands.iter().map(|c| {
        let mut row = [c.t as u32, c.y as u32, c.a as u32, c.b as u32, c.i as u32,0,0,0,0,0];
        if let Act::Equip(i,t,slot) = c.act {
            let it = g.piece(i).unwrap();
            let consume = g.d.it(it.id).kind.as_deref().is_some_and(|s|s.starts_with("consume_on_equip"));
            row[9] = consume as u32;
            if let Some(s) = slot {
                let p = g.piece(t).unwrap();
                let old = &p.items[s];
                let rec = g.d.it(old.id);
                row[5] = sh.tabs.vocab.item_idx[old.id as usize] as u32;
                let mut items: Vec<_> = p.items.iter().map(|x|x.id).collect();
                let before = mask(g.piece_bonds_c(p.id,&items,None));
                items.remove(s);
                let after = mask(g.piece_bonds_c(p.id,&items,if consume {None} else {Some(it.id)}));
                row[6] = mask(crate::bonds::granted_bonds_by_morph(g.d,&[old.id]));
                row[7] = after & !before;
                row[8] = before & !after;
                row[9] |= 4;
                if rec.raw["buffs"].as_array().is_some_and(|bs|bs.iter().any(|b|
                    b["key"].as_str().is_some_and(|k| k.contains("destory") || k.contains("destroy")))) { row[9] |= 2; }
            }
        }
        row
    }).collect();
    let dyns: Vec<_> = cands.iter().flat_map(|c| c.dy[..cands::dyn_w()].iter().copied()).collect();
    json!({"ids":tk.i,"floats":tk.f,"pointers":tk.ptr,"actions":ids,"dynamic":dyns})
}

// A visible stack can receive all charges of this owner's same token. Otherwise
// reserve one free bench slot per distinct stack, in Rust recall order.
fn fixed_summons(g: &Game) -> Vec<Key> {
    let mut free = g.hand.iter().filter(|p| p.is_none()).count();
    let mut stacks: Vec<_> = g.hand.iter().flatten().filter(|p| p.kind == Kind::Token)
        .map(|p| (p.owner_uid,p.id)).collect();
    let mut fixed = Vec::new();
    for (k,p) in &g.board.v {
        if p.kind != Kind::Token || stacks.contains(&(p.owner_uid,p.id)) { continue; }
        if free == 0 { fixed.push(*k); }
        else { free -= 1; stacks.push((p.owner_uid,p.id)); }
    }
    fixed
}

#[cfg(test)]
#[test]
fn wolf_rule_checks_summon_capacity() {
    let d = Box::leak(Box::new(Data::load(&crate::data::version_dir(), "mode_single_20")));
    let mut g = Game::new(d, 4242);
    g.round = 12; g.phase = Phase::Prep; g.ready = false; g.alive = true;
    let tid = d.token_ix["token_10030_mlyss_wtrman"];
    let mut t = g.new_piece(Kind::Token, tid);
    t.owner_uid = Some(43);
    g.board.set((9,7), t.clone());
    for i in 0..g.hand.len() { g.hand[i] = Some(g.new_piece(Kind::Chess,0)); }
    assert_eq!(fixed_summons(&g), vec![(9,7)]);
    g.hand[0] = None;
    assert!(fixed_summons(&g).is_empty());
    let mut stack = g.new_piece(Kind::Token,tid);
    stack.owner_uid = Some(41);
    g.hand[0] = Some(stack);
    assert_eq!(fixed_summons(&g), vec![(9,7)]);
    g.hand[0].as_mut().unwrap().owner_uid = Some(43);
    assert!(fixed_summons(&g).is_empty());
    let mut hidden = g.new_piece(Kind::Token,tid);
    hidden.owner_uid = Some(41);
    let uid = hidden.uid;
    g.stow(hidden,true,None);
    assert!(g.temp_pieces().contains(&uid));
    assert!(g.move_to_board(uid,10,5,crate::game::Dir::Right).is_err());
}

pub(crate) fn encoded_joint_state(g: &mut Game, wave: &teach::WaveJs, boss: bool, learned: bool) -> Value {
    let mut state = teach::state_of(g, wave, boss);
    if !learned { return state; }
    let pieces = state["pieces"].as_array_mut().unwrap();
    pieces.retain(|p| p["kind"] != "token");
    // A fixed generation order: melee, ranged, then bench/context pieces.
    // Identical card instances are tied only for execution, never as network features.
    pieces.sort_by_cached_key(|p| {
        let uid = p["uid"].as_u64().unwrap_or(0) as u32;
        let Some(op) = g.piece(uid).filter(|op| op.kind == Kind::Chess) else {
            return (3, String::new(), false, -1, Vec::new(), uid);
        };
        let group = if p["at"].is_null() { 2 } else if g.d.econ().chess_base_pos(op.id) == "melee" { 0 } else { 1 };
        let mut equipment: Vec<_> = op.items.iter().map(|x| g.d.it(x.id).id.clone()).collect();
        equipment.sort();
        let skill = g.d.econ().chess_skill.get(op.id as usize).copied().flatten().unwrap_or(-1);
        (group, g.d.ch(op.id).id.clone(), g.d.ch(op.id).is_golden, skill, equipment, uid)
    });
    let mut counts = std::collections::BTreeMap::new();
    let fixed = fixed_summons(g);
    for p in g.board.v.iter().map(|(_, p)| p).chain(g.hand.iter().flatten()) {
        if p.kind != Kind::Token { continue; }
        let Some(owner) = p.owner_uid else { continue; };
        if !g.board.v.iter().any(|(_, x)| x.kind == Kind::Chess && x.uid == owner) { continue; }
        *counts.entry((owner, p.id)).or_insert(0) += p.count.unwrap_or(1).max(1);
    }
    let mut ordered: Vec<_> = counts.into_iter().collect();
    ordered.sort_by_cached_key(|((owner,id),_)| {
        let slot = pieces.iter().position(|p| p["uid"].as_u64() == Some(*owner as u64)).unwrap_or(usize::MAX);
        (slot, g.d.token_ids[*id as usize].clone())
    });
    for ((owner, id), count) in ordered {
        let op = g.piece(owner).unwrap();
        let adjacent = g.d.token_ids[id as usize] == "token_10032_jesca2_jckshd";
        let relation = if adjacent || g.d.econ().token_owner_range(id) { 1 }
            else if g.d.econ().token_owner_range_outside(id) { 2 } else { 0 };
        let offsets = if adjacent { vec![(0,1),(1,0),(0,-1),(-1,0)] } else { g.d.econ().owner_range_grid(op.id) };
        let mut locked = fixed.iter().filter_map(|k| {
            let p = g.board.get(*k)?;
            (p.owner_uid == Some(owner) && p.id == id).then(|| json!([
                crate::game::key_str(*k),p.dir.unwrap_or(crate::game::Dir::Right).as_str()]))
        });
        for _ in 0..count {
            pieces.push(json!({"kind":"token", "id":g.d.token_ids[id as usize], "wolfToken":id,
                "stayOnly":locked.next(),
                "owner":owner, "relation":relation, "offsets":offsets, "place":g.d.econ().token_place_class(id),
                "range":crate::bot::summon_range(g.d,id,Some(op.id)), "at":null}));
        }
    }
    state["wolfJoint"] = json!(true);
    state
}

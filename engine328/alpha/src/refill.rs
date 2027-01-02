// Wolf6.3: the return mask is relaxed only after regular preparation ends.
// All counters reset before a preparation. Archived prefixes do not emit PPO steps.
#[derive(Default)]
struct Refill {
    forced_bench: bool,
    bench: Vec<(u32,usize,bool)>,
    filled: Vec<(u32,usize)>,
    charge: Vec<usize>,
    before: usize,
    full_after_bench: usize,
    locked_before: usize,
}

fn note_bench(g:&Game, act:&Act, s:&mut Pressure) {
    if let Act::Bench(uid) = act {
        // A restored prefix is never assigned a training index.
        let index=s.native_rows.len().saturating_sub(1);
        s.refill.bench.push((*uid,index,s.refill.forced_bench));
        if g.hand.iter().all(Option::is_some) { s.refill.full_after_bench+=1; }
    }
}

// Re-run legality after each move: the hand, summons and terrain may change.
// Never call the forced-course mask here. It can request selling or another withdrawal.
pub(crate) fn refill_after_prep(g:&mut Game, sh:&Shared, st:&St, benched:&[u32]) {
    let vacancies=(g.deploy_cap()-g.deploy_count()).max(0) as usize;
    STATE.with(|cell|cell.borrow_mut().as_mut().unwrap().refill.before=vacancies);
    if vacancies==0 || !g.hand.iter().flatten().any(|p|p.kind==Kind::Chess) {return}
    for i in 0..vacancies {
        if g.deploy_count()>=g.deploy_cap() {break}
        let ctx=g.cctx(&sh.tabs);
        let choices=refill_candidates(g,sh,&ctx);
        if choices.is_empty(){break}
        if i==0 {
            let locked=choices.iter().filter(|c|matches!(c.act,Act::Field(u) if benched.contains(&u))).count();
            STATE.with(|cell|cell.borrow_mut().as_mut().unwrap().refill.locked_before=locked);
        }
        // "econ" preserves the same input, exploration offsets and behavior log-probability.
        let k=choose(g,sh,&ctx,st,"econ",&choices,None);
        let act=&choices[k].act;
        let Act::Field(uid)=*act else{unreachable!()};
        let n=g.deploy_count();
        let src=source_before(g,act);
        assert!(g.apply_cand(act) && g.deploy_count()==n+1,"2A: invalid field move");
        record_action(g,act,None,0.,src);
        accepted(g,act,false);
        STATE.with(|cell|{
            let mut guard=cell.borrow_mut();
            let s=guard.as_mut().unwrap();
            let refill=&mut s.refill;
            refill.filled.push((uid,s.native_rows.len().saturating_sub(1)));
            if let Some(&(_,idx,false))=refill.bench.iter().find(|x|x.0==uid) {
                refill.charge.push(idx);
            }
        });
    }
}

// Shared by simulator and external requests. No temporary summons or shop actions.
pub(crate) fn refill_candidates(g:&mut Game,sh:&Shared,ctx:&Ctx)->Vec<Cand> {
    if g.deploy_count()>=g.deploy_cap() {return vec![]}
    let ex=cands::EnumExtra{froze:true,fielded:&[],benched:&[],linked:&[]};
    let mut choices=g.wolf_econ(&sh.tabs,&sh.gains,ctx,&ex,true);
    choices.retain(|c|match c.act {
        Act::Field(uid)=>g.hand.iter().flatten().any(|p|p.uid==uid && p.kind==Kind::Chess)
                  && g.prep_field_tile(uid).is_some(),
        _=>false,
    });
    choices
}

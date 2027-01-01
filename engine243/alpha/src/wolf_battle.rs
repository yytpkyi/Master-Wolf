use serde_json::{json,Value};
use simcore::{engine::Battle,pack::Pack};

const VERSION: &str = "act3autochess@V3_1_1";
const FPS:f64=30.;
thread_local! {
    static PACK:Pack={
        let path=std::env::var("WOLF_BATTLE_PACK").expect("missing WOLF_BATTLE_PACK");
        let pack=if std::env::var_os("WOLF_TRAIN_LAZY").is_some() {
            Pack::training_file(&path)
        } else {
            Pack::parse(&std::fs::read(path).expect("cannot read simcore battle.json"))
        }.expect("invalid battle.json");
        assert_eq!(pack.version(),VERSION);
        pack
    };
}

pub fn init(){PACK.with(|_| ());}

fn prepare(spec:&mut Value)->Battle {
    spec["version"]=json!(VERSION);
    // v0.3.1 no longer accepts the unused seat LP snapshot. The caller
    // owns team LP and applies leaks and overtime from the live field.
    if matches!(spec["kind"].as_str(),Some("boss"|"hidden")) {
        spec["players"][0].as_object_mut().unwrap().remove("lpForBoss");
    }
    if spec["sharedBoss"].is_null(){spec.as_object_mut().unwrap().remove("sharedBoss");}
    if spec["kind"]=="unite" {
        let player=&mut spec["players"][0];
        if let Some(temp)=player.as_object_mut().unwrap().remove("tempLayers") {
            if let Some(gains)=temp.as_object(){
                for (id,gain) in gains {
                    if player["bonds"][id]["active"]==true && gain.as_f64().unwrap_or(0.)>0. {
                        player["bonds"][id]["tempLayers"]=gain.clone();
                    }
                }
            }
        }
    }
    if let Some(path)=std::env::var_os("SH_DUMP_BATTLES").filter(|_|spec["kind"]=="normal") {
        use std::io::Write;
        let mut f=std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        writeln!(f,"{}",json!({"spec":spec})).unwrap();
    }
    PACK.with(|p| Battle::prepare(spec,p).and_then(|x| x.build()))
        .unwrap_or_else(|e|panic!("simcore {} round {} seed {}: {}",spec["kind"],spec["round"],spec["seed"],e))
}

thread_local! {pub static LAST: std::cell::RefCell<Value> = std::cell::RefCell::new(Value::Null);}
fn finish(mut b:Battle)->Value {
    LAST.with(|v|v.replace(serde_json::json!(b.wolf_gains())));
    if b.result().is_none(){b.force_end("timeout");}
    let result=b.take_settlement().expect("missing battle result").result.to_value();
    assert_eq!(result["errors"],0,"simcore battle failed");
    assert!(result["perPlayer"]["ai_0"].is_object(),"missing player result");
    result
}

pub fn ordinary(mut spec:Value)->(Value,usize,(usize,f64)){
    let mut b=prepare(&mut spec);
    while b.result().is_none() && b.tick()<3700*30 {
        b.step().expect("simcore normal/unite");
    }
    let (killed,spawned,last)=b.wolf_rescue();
    let mut result=finish(b);
    (result["perPlayer"]["ai_0"].take(),killed,(spawned,last))
}

pub fn leader(mut spec:Value,team:&mut f64,lt:f64,scale:f64,drain:f64,max:f64)->crate::teach::FinalOut {
    let mut b=prepare(&mut spec);
    b.enable_match_events();
    let mut applied=0.;
    let mut hp=max;
    let mut by_uid=std::collections::BTreeMap::<u64,f64>::new();
    while b.result().is_none() && b.tick()<3700*30 {
        b.step().expect("simcore boss/hidden");
        for event in b.take_match_events(){
            let amount=event[1].as_f64().unwrap_or(0.).max(0.);
            match event[0].as_str(){
                Some("enemyLeak"|"lpLoss")=>*team=(*team-amount).max(0.),
                Some("hit")=>{
                    let mut source=&event[2];
                    while let Some(parent)=source.get("ownerUnit").filter(|p|p.is_object()){
                        source=parent;
                    }
                    if source["kind"]=="op" {
                        if let Some(uid)=source["uid"].as_u64(){
                            *by_uid.entry(uid).or_default()+=amount.min(hp);
                        }
                    }
                    hp=(hp-amount).max(0.);
                },
                _=>{}
            }
        }
        let due=((b.tick() as f64/FPS/scale-lt).floor().max(0.))*drain;
        *team=(*team-(due-applied).max(0.)).max(0.);
        applied=due;
        if *team<=0. && hp>0. && b.result().is_none(){b.force_end("forced");}
    }
    let ticks=b.tick() as usize;
    let mut result=finish(b);
    let left=result["bossHpLeft"].as_f64().expect("missing boss pool");
    let mut pp=result["perPlayer"]["ai_0"].take();
    pp["damageByUid"]=json!(by_uid);
    let bseed=spec["seed"].as_u64().unwrap() as u32;
    crate::teach::FinalOut{victory:left<=0.,pp,reason:result["reason"].as_str().map(str::to_owned),
        elapsed_real:ticks as f64/FPS/scale,ticks,spec,pool:(left,max),lt,scale,bseed,tally:vec![]}
}

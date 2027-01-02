# -*- coding: utf-8 -*-
"""Build a self-contained paired benchmark report. This reader never imports torch."""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev
from itertools import combinations
from collections import Counter
from html import escape
from math import sqrt, isfinite

D = Path(__file__).resolve().parent
NAMES = {"243":"Wolf6-243", "277":"Wolf6.3-277", "320":"Wolf6.3-320",
         "323":"Wolf6.4-323", "328":"Wolf6.4-328", "ark":"AlphaArk 0.4.0"}
ECON = {"miraShip", "visiShip", "investShip"}
PHASES = {"boss":"领袖", "hidden":"隐秘核心"}
GROUPS = {"all":"全部种子", "open":"莱塔尼亚可用", "banned":"莱塔尼亚禁用",
          "first":"前 512 个种子", "second":"后 512 个种子"}
HEROES = ["维什戴尔", "莫菲丝", "赤刃明霄陈", "荒芜拉普兰德", "霍尔海雅", "艾雅法拉"]
def avg(values):
    x=list(values)
    return mean(x) if x else None

def win(g, phase="hidden"):
    return int(bool(g[phase] and g[phase]["won"]))

def read_inputs(strict=True):
    meta=json.loads((D/"manifest.json").read_bytes())
    assert meta["cultivation"]=="ark04" and meta["count"]==1024 and meta["hp"]==4 and meta["life"]==18
    assert meta["engine"]=="simcore-0.3.4-r8" and not meta["courses"] and not meta["arkSearch"]
    start=meta["start"]
    expected=set(range(start,start+meta["count"]))
    data={}
    bans={}
    for tag in NAMES:
        p=D/(tag+".jsonl.gz")
        if not strict and not p.exists(): continue
        games={}
        for line in gzip.decompress(p.read_bytes()).splitlines():
            if not strict and not line.endswith(b"}"): continue
            g=json.loads(line)
            s=g["seed"]
            assert tag==g["tag"] and s in expected and s not in games
            assert type(g["ban"]) is bool and bans.setdefault(s,g["ban"])==g["ban"]
            assert g["fallback"]==0 and 0<g["rounds"]<=15
            assert set(g["audit"])<={"p1_c0","p1_c3"} and sum(g["audit"].values())>0
            assert (not g["hidden"]) or win(g,"boss")
            if tag=="ark":
                assert g["reused"]==(s<start+512)
            else:
                assert g["normal"]+int(bool(g["boss"]))+int(bool(g["hidden"]))==g["rounds"]
                assert g["filled"]<=g["fields"]
                assert g["filled"]==0 if tag=="243" else g["returns"]<=g["filled"]
            for ph in PHASES:
                r=g[ph]
                if not r: continue
                assert 0<=r["damageFraction"]<=1 and r["poolMaxHp"]>0
                assert r["battleSeconds"]>=0 and isfinite(r["battleSeconds"])
                assert all(v>=0 and isfinite(v) for v in r["damageByUid"].values())
                if r["won"]:assert r["damageFraction"]>0.99999
            games[s]=g
        if strict:assert set(games)==expected, (tag,len(games))
        if games:data[tag]=games
    return meta,data,bans

def phase_stats(games,ph):
    rows=[g[ph] for g in games if g[ph]]
    wins=[r for r in rows if r["won"]]
    hp=sum(r["poolMaxHp"]*r["damageFraction"] for r in rows)
    dmg=Counter()
    on=Counter()
    for r in rows:
        names={str(u[0]):u[1] for u in r["geometry"]}
        on.update(set(names.values()))
        for uid,d in r["damageByUid"].items():
            dmg[names.get(uid,"其他来源")]+=d
    leaders=[dict(name=name,played=on[name],usage=on[name]/len(rows),
                  hp=dmg[name],share=dmg[name]/hp if hp else 0)
             for name in sorted(on.keys()|dmg.keys(),key=lambda k:(-dmg[k],k))]
    return dict(reached=len(rows),wins=len(wins),rate=len(wins)/len(games),
                reach_rate=len(rows)/len(games),conditional=len(wins)/len(rows) if rows else None,
                damage=avg(r["damageFraction"] for r in rows),kill_s=avg(r["battleSeconds"] for r in wins),
                all_damage=avg(g[ph]["damageFraction"] if g[ph] else 0 for g in games),
                loss_damage=avg(r["damageFraction"] for r in rows if not r["won"]),
                attribution=sum(dmg.values())/hp if hp else None,leaders=leaders)

def field(g):
    return g["withdrawals"]+g["fields"]

def stats(tag,games):
    out={"n":len(games),"rounds":avg(g["rounds"] for g in games),
         "units_verified":sum(sum(g["audit"].values()) for g in games)}
    for ph in PHASES:out[ph]=phase_stats(games,ph)
    if tag=="ark":return out
    out.update({k:avg(g[k] for g in games) for k in
                ("fields","withdrawals","returns","filled","filledRounds","shop","normalLeaks")})
    out["empty_rounds"]=sum(g["empty"] for g in games)
    out["limit_rounds"]=sum(g["limits"] for g in games)
    out["moves"]=avg(map(field,games))
    out["moves_per_round"]=sum(map(field,games))/sum(g["rounds"] for g in games)
    out["returns_per_round"]=sum(g["returns"] for g in games)/sum(g["rounds"] for g in games)
    out["has_returns"]=avg(int(g["returns"]>0) for g in games)
    out["active"]=avg(g["endLayers"]["battle"]+g["endLayers"]["economy"] for g in games)
    perms=[g["endLayers"]["permanent"] for g in games]
    out["permanent"]=avg(sum(x.values()) for x in perms)
    out["economy"]=avg(sum(x.get(k,0) for k in ECON) for x in perms)
    out["battle"]=out["permanent"]-out["economy"]
    out["core_permanent"]=avg(sum(g["endLayers"]["permanent"].values()) for g in games if g["hidden"])
    for name in ("miraShip","visiShip","arcaneShip","skillfulShip","preciShip"):
        out[name]=avg(x.get(name,0) for x in perms)
    return out

def paired(a,b,ph):
    # Each outcome is a difference within one seed. Positive favors b for win rates.
    same=[(x[ph],y[ph]) for x,y in zip(a,b) if win(x,ph) and win(y,ph)]
    delta=[win(y,ph)-win(x,ph) for x,y in zip(a,b)]
    n=len(delta)
    d=mean(delta)
    se=stdev(delta)/sqrt(n) if n>1 else 0
    gained,lost=delta.count(1),delta.count(-1)
    return dict(n=n,gained=gained,lost=lost,delta=d,lo=d-1.96*se,hi=d+1.96*se,
                both=len(same),same_delta_s=avg(y["battleSeconds"]-x["battleSeconds"] for x,y in same),
                reach_delta=avg(int(bool(y[ph]))-int(bool(x[ph])) for x,y in zip(a,b)))

def summarize(data,bans,meta):
    common=sorted(set.intersection(*(set(g) for g in data.values())))
    results={}
    for key in GROUPS:
        ids=[s for s in common if {"all":True,"open":not bans[s],"banned":bans[s],
              "first":s<meta["start"]+512,"second":s>=meta["start"]+512}[key]]
        if not ids:continue
        batch={k:[games[s] for s in ids] for k,games in data.items()}
        models={tag:stats(tag,gs) for tag,gs in batch.items()}
        pairs={}
        for a,b in combinations(batch,2):
            pairs[a+"-"+b]={ph:paired(batch[a],batch[b],ph) for ph in PHASES}
        results[key]=dict(n=len(ids),models=models,pairs=pairs)
    return results

def pct(v):
    return "—" if v is None else f"{v*100:.2f}%"
def pp(v):
    return "—" if v is None else f"{v*100:+.2f}"
def num(v):
    return "—" if v is None else f"{v:.2f}"
def secs(v):
    return "—" if v is None else f"{v:+.2f}"
def table(headers,rows):
    def row(tag,items):
        return "<tr>"+"".join(f"<{tag}>{v}</{tag}>" for v in items)+"</tr>"
    return '<div class="scroll"><table><thead>'+row("th",headers)+'</thead><tbody>'+''.join(row("td",r) for r in rows)+'</tbody></table></div>'
def bar(p):
    return f'<span class="score" style="--pc:{p*100:.2f}%">{pct(p)}</span>'
def interval(p):
    return f'{p["lo"]*100:+.2f} 至 {p["hi"]*100:+.2f}'
def top(r):
    return "　".join(escape(o["name"])+" "+pct(o["share"]) for o in r["leaders"][:3])
def caption(h,text):
    return f'<h2>{h}</h2><p>{text}</p>'

def section(key,result):
    models,pairs=result["models"],result["pairs"]
    by_rate=sorted(models,key=lambda k:-models[k]["hidden"]["wins"])
    wolf=[k for k in models if k!="ark"]
    order=[p for p in ("320-328","320-323","323-328","277-320","243-320","243-328","328-ark") if p in pairs]
    order.extend(p for p in pairs if p not in order)
    output=[f'<section id="{key}"><div class="head"><h1>{GROUPS[key]}</h1><strong>每款 {result["n"]:,} 局</strong></div>']
    add=output.append
    add(caption("从开局到通关","均以本组全部开局为分母，按核心通关率排序。打赢领袖后仍可能未进入核心。"))
    add(table(["模型","领袖到达","领袖击败","核心到达","核心通关","通关率","核心打掉血量¹"],
             [[NAMES[k],m["boss"]["reached"],pct(m["boss"]["rate"]),m["hidden"]["reached"],
               m["hidden"]["wins"],bar(m["hidden"]["rate"]),pct(m["hidden"]["all_damage"])]
              for k in by_rate for m in [models[k]]]))
    add('<p>¹ 未进核心记 0，击杀记 100%。下方的交战表另算进场后的表现。</p>')
    for ph,title in PHASES.items():
        add(caption(title+"交战","只统计实际打到本关的对局。耗时只计击杀局，失败伤害只计进场后未击杀的对局。"))
        add(table(["模型","交战","击杀","交战胜率","平均打掉血量","失败伤害","击杀均时 / 秒"],
                  [[NAMES[k],m["reached"],m["wins"],pct(m["conditional"]),pct(m["damage"]),
                    pct(m["loss_damage"]),num(m["kill_s"])] for k in by_rate for m in [models[k][ph]]]))
    add(caption("逐种子比较","箭头右侧减左侧。扭转与丢失分别指核心由负转胜和由胜转负的局数。通关差、领袖差和区间均用百分点，耗时差只取双方均通关的种子，负值代表右侧更快。"))
    def pair_row(key):
        a,b=key.split("-")
        p=pairs[key]["hidden"]
        return [" → ".join(z if z!="ark" else "AlphaArk" for z in (a,b)),
                pp(pairs[key]["boss"]["delta"]),p["gained"],p["lost"],'<b>'+pp(p["delta"])+'</b>',
                interval(p),p["both"],secs(p["same_delta_s"])]
    hd=["模型 A → B","领袖差","扭转","丢失","通关差","约 95% 配对区间","同胜","耗时差 / 秒"]
    add(table(hd,[pair_row(k) for k in order[:7]]))
    if len(order)>7:
        add('<details><summary>另 '+str(len(order)-7)+' 组配对</summary>'+table(hd,[pair_row(k) for k in order[7:]])+'</details>')
    add('<p>将每个种子的通关差记为 −1、0 或 1，以均值加减 1.96 个标准误估算区间。区间跨 0 时涨跌方向仍不确定。多组比较未做多重检验校正，分组结果仅供诊断。</p>')
    if wolf:
        add(caption("部署与撤回","上下场合计按干员动作计数，上场已包含补员。同轮撤回后再次上场按同一个 UID 统计，不包含单独部署召唤物。AlphaArk 的动作记录口径不同。"))
        add(table(["模型","上场 / 局","撤回 / 局","合计 / 局","合计 / 回合","撤后再上 / 局","补员 / 局","每局最高商店等级均值"],
                  [[NAMES[k],num(m["fields"]),num(m["withdrawals"]),num(m["moves"]),num(m["moves_per_round"]),
                    num(m["returns"]),num(m["filled"]) if k!="243" else "—",num(m["shop"])] for k in wolf for m in [models[k]]]))
        add(caption("终局盟约","永久层数含未激活盟约，不含战斗内临时层。激活层单独列出。提前失败也计入终局，最后一列仅取打到核心的局。"))
        add(table(["模型","永久合计","战斗","运营","已激活","远见","奇迹","奥术","进核心局永久合计"],
                  [[NAMES[k]]+[num(models[k][c]) for c in ("permanent","battle","economy","active","visiShip","miraShip","arcaneShip","core_permanent")] for k in wolf]))
    add(caption("主要输出干员","每名干员的总伤害除以该模型在本关实际打掉的总血量。召唤物按内核归属计入，未归到具体干员的损伤保留在分母中。"))
    for ph,title in PHASES.items():
        add(table([title,"累计伤害占比前三","可归因比例"],
                  [[NAMES[k],top(models[k][ph]),pct(models[k][ph]["attribution"])] for k in by_rate]))
    add('<details><summary>查看核心战特定干员的出场率和伤害占比</summary><p>各格依次为实际进入核心后的出场率、累计伤害占比。</p>')
    def role_cell(k,name):
        person=next((x for x in models[k]["hidden"]["leaders"] if x["name"]==name),None)
        if not person:return "—"
        return pct(person["usage"])+" / "+pct(person["share"])
    add(table(["模型"]+HEROES,[[NAMES[k]]+[role_cell(k,h) for h in HEROES] for k in by_rate]))
    add('</details><a class="back" href="#top">返回报告顶部 ↑</a></section>')
    return "".join(output)

STYLE = """
*{box-sizing:border-box}
html{font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;color:#16293a;background:#edf2f6}
body{margin:auto;padding:0 0 48px}
main,header>div,nav>div{width:min(1200px,96vw);margin:auto}
header{background:#10283d;color:white;padding:42px 0 28px}
header small{letter-spacing:2px;color:#79dbca;font-weight:bold}
h1,h2{line-height:1.25;margin:0}
header h1{font-size:clamp(28px,4vw,44px);margin:10px 0}
header p{color:#cfdeea;font-size:16px;max-width:950px}
.facts{display:flex;gap:8px;flex-wrap:wrap}
.facts span{border:1px solid #456173;border-radius:5px;padding:5px 10px}
nav{position:sticky;top:0;background:#fff;z-index:2;border-bottom:1px solid #d1dde6}
nav>div{display:flex;gap:6px;padding:10px 0;overflow:auto}
nav a,.back,summary{color:#056c65;text-decoration:none;font-weight:600;cursor:pointer}
nav a{font-size:14px;white-space:nowrap;background:#eef7f6;padding:6px 11px;border-radius:6px}
nav a:hover,nav a:focus{background:#c9e9e5}
section{margin:18px auto 0;background:white;border:1px solid #d9e2ea;padding:clamp(14px,3vw,32px);border-radius:12px;scroll-margin-top:72px}
.head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding-bottom:15px;border-bottom:1px solid #dae4ea}
.head h1{font-size:26px}
.head strong{color:#06675f}
h2{font-size:18px;margin:26px 0 6px}
p{color:#4d6476;margin:6px 0 12px}
.scroll{overflow-x:auto;margin-bottom:10px}
table{border-collapse:collapse;text-align:right;white-space:nowrap;min-width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;border-bottom:1px solid #e6ebef}
th{background:#eef3f6;font-size:13px;color:#42596d}
th:first-child,td:first-child{text-align:left;font-weight:600}
tbody tr:hover{background:#f0faf8}
.score{display:inline-block;width:110px;color:#075f58;font-weight:bold;background:linear-gradient(90deg,#c9ece5 var(--pc),#eef4f6 var(--pc));padding:4px 8px;border-radius:4px}
details{margin:14px 0}
summary{padding-bottom:6px}
.back{display:block;margin:18px 0 0;text-align:right}
@media print{nav,.back{display:none}header{background:white;color:#10283d}header p,header small{color:#233746}section{break-before:page;margin:0;padding:8px}th,td{padding:4px}body{font-size:10px}.scroll{overflow:visible}table{break-inside:avoid}}
"""
def page(meta,results):
    total=sum(m["units_verified"] for m in results["all"]["models"].values())
    count=sum(m["n"] for m in results["all"]["models"].values())
    nav=''.join(f'<a href="#{k}">{GROUPS[k]} · {g["n"]}</a>' for k,g in results.items())
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Master-Wolf · 同种子压力评测</title><style>{STYLE}</style></head><body id="top">
<header><div><small>MASTER-WOLF　 /　 EVALUATION</small><h1>单人压力测试 · 六模型对照</h1>
<p>三名模拟队友抢牌且不参战。每局从 18 点生命开始，独自挑战四人血量的领袖和隐秘核心。全程使用复奏，关闭兜底、专项课程和历史复练。</p>
<div class="facts"><span>{count:,} 局</span><span>ark04 养成</span><span>simcore 0.3.4 · r8 修正版</span><span>逐回合核验 {total:,} 条干员输入</span></div></div></header>
<nav><div>{nav}<a href="#method">测试说明</a></div></nav>
<main>{''.join(section(k,v) for k,v in results.items())}
<section id="method"><div class="head"><h1>测试说明</h1></div>
<p>六个版本使用同一战斗内核、同一养成口径和同一组种子，减少了模拟器版本及养成差异对横向比较的干扰，结论相对更可靠。技能、模组和决策方法仍有区别。Wolf 仅验证复奏，阿米娅、歌利亚等无需主动技能的白板开局原则上可另测，本文不外推其实战胜率。</p><h2>与 GitHub 首批报告的关系</h2><p>沿用 release6 单人压力组的种子范围、分母及主战统计口径，在本地 Windows 评测器上使用新版内核和统一养成。历史发布版使用 simcore 0.3.1 / r4，Wolf6-243 当时通关 647 / 1,024（63.18%）。本次采用 0.3.4 / r8 修正版。旧版成绩只作背景，不计入本次排名。</p>
<h2>一致的条件</h2><p>使用 {meta['start']} 至 {meta['start']+meta['count']-1} 的连续种子，每个模型各跑一次。逐局核对莱塔尼亚禁用状态，有莱指可用，不要求曾激活。策略动作会改变后续选项和交战情况。</p>
<p>统一使用 ark04 养成。实际送入战斗的干员均为 potential 1，六星及自选为 cultivate 3，其他普通干员为 0。按干员 ID 逐项对照输入配置。战斗版本为 {escape(meta['revision'])}，没有站位回退。</p>
<h2>保留的版本差异</h2><p>各模型沿用配套技能、模组及自选配置。Wolf 使用贪心运营和束宽 16 的站位网络。243 沿用原有上下场规则，277、320、323、328 使用 2A 补员。277 与 320 使用冻结的 243 站位，323 与 328 已联合更新运营与站位。AlphaArk 采用 v0.4.0 的配套模型，关闭额外搜索。这是整套策略对比，无法单独归因于某一项改动。</p>
<h2>数据来源</h2><p>五个 Wolf 均重新评测。AlphaArk 前 512 局复用同一战斗适配器、数据包和权重下的存档，核对战斗输入并抽查回放。后 512 局为补测。前半段种子用于过往对照，后半段可独立查看新一批结果。击杀时长使用模拟内核的 battleSeconds，取进场到击杀的均值。</p>
<p>保留评测暂停前完成的 320、323、328 各 1,024 局和 243 的 65 局。续测改用 release6 的主阵型转发方式。两批 Wolf 主线束宽均为 16，均不做局部试算。调度的候选采样参数从 16 调为 1，合批等待上限从 200 调为 300 微秒。没有对两种调度做逐局等价性复测。</p>
<p>训练日志含随机动作。每批采样先于本次 PPO 更新，因此即使使用相同养成，训练日志的胜率也不能替代这次固定策略评测。</p>
<a class="back" href="#top">返回报告顶部 ↑</a></section></main></body></html>"""

def report():
    meta,data,bans=read_inputs()
    result=summarize(data,bans,meta)
    assert all(g["n"]==1024 for g in result["all"]["models"].values())
    assert result["open"]["n"]+result["banned"]["n"]==meta["count"]
    doc=page(meta,result)
    rows=[]
    pairs=[]
    roles=[]
    for group,z in result.items():
        for k,m in z["models"].items():
            row={"group":GROUPS[group],"model":NAMES[k]}
            row.update({key:v for key,v in m.items() if key not in PHASES})
            for ph in PHASES:
                row.update({ph+"_"+key:v for key,v in m[ph].items() if key!="leaders"})
                roles.extend(dict(group=GROUPS[group],model=NAMES[k],phase=PHASES[ph],**a) for a in m[ph]["leaders"])
            rows.append(row)
        for k,v in z["pairs"].items():
            a,b=k.split("-")
            for ph,p in v.items():pairs.append(dict(group=GROUPS[group],a=NAMES[a],b=NAMES[b],phase=PHASES[ph],**p))
    for name,records in [("summary",rows),("paired",pairs),("operators",roles)]:
        with (D/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    (D/"summary.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
    (D/"report.html").write_text(doc,encoding="utf8")
    print("全部完成。每个模型 1,024 个相同种子，结果如下。")
    for tag,m in result["all"]["models"].items():
        print(f"{NAMES[tag]:16}  领袖 {pct(m['boss']['rate']):>7}  核心 {pct(m['hidden']['rate']):>7}")
    print(D/"report.html")

if __name__=="__main__":report()

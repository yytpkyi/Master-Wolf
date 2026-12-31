"""Rebuild the self-contained HTML with Python's standard library."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def load(name):
    with (ROOT/'data'/f'{name}.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r['run']=='abyss-243' for r in rows)
    return rows

def table(rows, columns):
    def cell(r,k):
        x = r[k.strip('%#')]
        if not x: return '—'
        if k.startswith('%'): return f'{float(x):.2%}'
        if k.startswith('#'): return f'{float(x):.2f}'
        return escape(x)
    return '<div><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in columns.values())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{cell(r,k)}</td>' for k in columns)+'</tr>' for r in rows)+'</tbody></table></div>'

out = load('outcomes')
stages = {'boss':'领袖','hidden':'隐秘核心'}
def results(group):
    rows=[dict(r,stage=stages[r['stage']]) for r in out if r['group']==group]
    assert len(rows)==2 and all(int(r['won'])<=int(r['reached'])<=int(r['games']) for r in rows)
    return table(rows,{'stage':'关卡','games':'开局','reached':'到达','won':'击败','%winRate':'全局通过率','%conditionalWin':'到达后胜率','%damage':'伤害比例','#seconds':'击杀秒数','#medianSeconds':'中位秒数','%top3Share':'前三伤害'})
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Wolf6-243 · 单人压力评测</title>
<style>
body{background:#101b25;color:#eef7f9;font:16px/1.7 system-ui,sans-serif;margin:4vw auto;padding:0 4vw;max-width:1160px;font-variant-numeric:tabular-nums}h1{font-size:clamp(32px,5vw,58px);margin:0}b,small,summary{color:#72e1c5}b{display:block;font-size:clamp(23px,4vw,42px)}header{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}article,details,div{background:#192a39;border-radius:12px;padding:16px}p,article{color:#bad0dd}div{overflow:auto;max-height:480px}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:9px;border-bottom:1px solid #32485a}th{position:sticky;top:-16px;background:#244152}th:first-child,td:first-child{text-align:left}details{margin:14px 0}summary{cursor:pointer;font-weight:bold}tr:hover{background:#284658}h2{margin-top:36px}small{letter-spacing:2px}
</style><small>WOLF  /  06  ·  UPDATE 243</small><h1>一个人的四人血池</h1>
<p>单人压力模拟　·　复奏　·　固定种子 930641000 – 930642023　·　运营取最高分　·　站位束宽 16</p><header>"""
allrows={r['stage']:r for r in out if r['group']=='all'}
assert [int(allrows[s]['won']) for s in stages]==[802,647]
shop = next(r for r in load('economy') if r['group']=='all')
for title,value in [('开局',format(int(shop['n']),',')),
                    ('击败领袖',format(float(allrows['boss']['winRate']),'.2%')),
                    ('完全通关',format(float(allrows['hidden']['winRate']),'.2%')),
                    ('局均最高商店等级',format(float(shop['maxShopMean']),'.2f'))]:
    html+=f'<article>{title}<b>{value}</b></article>'
html+='</header><h2>从开局到核心</h2>'+results('all')+"""
<p>只模拟本方战斗，三席规则队友占牌。领袖与核心使用四人血量。伤害比例按到达该关的局求均值，击杀时间只算成功局。全局通过率分母包含未到达的局。模拟结果不能直接当作实机联机胜率。</p>
<h2>莱塔尼亚是否可用</h2><p>按开局禁用分组。可用组包含没有激活的对局，两组的其他可选干员也可能不同。</p>"""
for g,label in [('ban','禁用'),('open','可用')]:
    html+=f'<h3>{label}</h3>'+results(g)
html+='<h2>输出与成长</h2><p>点击标题展开。输出表按交战局平均伤害占比排列，召唤物伤害归属主人。每局前三会变化。</p>'
for s,title in stages.items():
    rows=[r for r in load('damage') if r['stage']==s and r['group']=='all']
    rows.sort(key=lambda r:-float(r['shareReached'] or 0))
    html+=f'<details open><summary>{title} · 输出贡献</summary>'+table(rows,{'operator':'干员','on':'上场','top1':'第一次数','top3':'前三次数','%shareOn':'上场时占比','%shareReached':'全部交战局占比'})+'</details>'
rows=[r for r in load('peaks') if r['group']=='all']
html+='<details open><summary>盟约 · 激活期间的永久层数峰值</summary><p>曾激活率以可用局为分母。每局只取激活时的最高永久层数，再在曾激活的局里计算分位数。P90 表示约九成样本不超过该数值。</p>'+table(rows,{'bond':'盟约','available':'可用','ever':'曾激活','%rate':'曾激活率','#mean':'均值','#p50':'P50','#p90':'P90','#p99':'P99','#maximum':'最高层','peakSeed':'峰值种子'})+'</details>'
html+='<details><summary>逐回合 · 仅统计到达该轮的局</summary>'+table([r for r in load('rounds') if r['group']=='all'],{'round':'轮次','reached':'到达','#shop':'商店等级','#activeBattle':'激活战斗层','#activeEcon':'激活运营层','#netGain':'净增','#arcaneGain':'奥术增量'})+'</details>'
html+='<h2>一个值得保留的负结果</h2><p>按评测器的中心与朝向判定，1,024 局中仅 1 局形成四合院。奖励设计体现训练意图，当前数据无法证明策略已经稳定掌握这种阵型。</p></html>'
(ROOT/'index.html').write_bytes(html.encode('utf8'))

from pathlib import Path
import csv,json
D=Path(__file__).parent
data={p.stem:list(csv.DictReader(p.open(encoding='utf-8-sig'))) for p in (D/'reports').glob('*.csv')}
assert len(data)==9 and json.loads((D/'reports/status.json').read_text())['complete']
style=(D.parent/'beam/comparison.html').read_text(encoding='utf8').split('<style>')[1].split('</style>')[0]
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Wolf6 × AlphaArk · 六组评测</title><style>STYLE
main{max-width:1340px} header{padding:22px 0}header small{color:#047871;letter-spacing:2px;font-weight:bold}
button,input{font:inherit;border:1px solid #ccdde4;border-radius:7px;background:white;padding:6px 10px;color:#19536b}button,th{cursor:pointer}button.on{background:#126d70;color:white}#grid{max-height:65vh;overflow:auto}th{position:sticky;top:0;background:#eff5fa;z-index:2}tr:hover{background:#edf7f6}td:first-child,th:first-child{position:sticky;left:0;background:#f8fafc}th:first-child{z-index:3}nav{margin:12px 0}.bar{background:linear-gradient(90deg,#cdeee5 var(--x),transparent 0)}.big{font-weight:bold;color:#00675e} @media print{#grid{max-height:none}nav{display:none}}
</style><main><header><small>master_wolf　/　RELEASE EVALUATION　·　6,144 局</small><h1>四个检查点与 AlphaArk 的同种子对照</h1>
<p>每组 1,024 局　·　种子 930641000 – 930642023　·　Wolf6 束宽 16　·　AlphaArk v0.4.0 关闭额外战斗搜索</p></header>
<article><h2>领袖与隐秘核心</h2><nav><select id=group></select></nav><div id=overview></div>
<p>压力组只模拟受测席战斗，保留队友占牌，领袖与核心为四人血池。单人 20 独立展示。通过率按组内全部对局计算，伤害为交战局平均削血比例，用时仅统计击杀局。</p></article>
<article><h2>压力组配对比较</h2><p id=lead></p><p>差值为前者减后者。区间为按种子配对的近似 95% 置信区间，跨过零时不宜断言优劣。单人 20 不参与排名。</p></article>
<article><h2>完整指标浏览器</h2><nav id=tabs></nav><p id=guide></p><nav id=filters></nav><p id=count></p><div id=grid></div></article>
<p>开战与结算分别采样。未到达、未激活及无统计值显示为 —。两组即使种子相同，出牌路线仍可能不同。点击表头排序，搜索框可筛选干员或盟约。数据全部内嵌，可断网打开。</p></main><script>
const db=DATA,$=id=>document.getElementById(id),cols={
outcomes:'组别 关卡 分组 局数 到达 击败 通过率 到达率 到达后胜率 伤害比例 平均秒 中位秒 前三占比',
peaks:'组别 分组 盟约 ID 可用 曾激活 激活率 首次回合 无层数 样本 均值 P50 P90 P99 最大 最高种子 领袖到达 领袖激活 领袖激活率 领袖均层 核心到达 核心激活 核心激活率 核心均层',
damage:'组别 关卡 分组 干员 到达 上场 第一次数 前三次数 上场场均占比 到达场均占比',
operator_usage:'组别 分组 干员 局数 入池或自选 选入助战 曾获得 直接购买 曾上场 获得后上场率 转职 领袖上场 核心上场',
courtyard:'组别 分组 中心 限制 母样本 成型 成型率 触发局 首次回合 直接层均值 单轮最大 完整窗口 前三轮层 后三轮层 前三轮远见币 后三轮远见币 成型局 到达 击败 通关率 到达率 到达后胜率 伤害比例 平均秒 中位秒 前三占比',
economy:'组别 分组 局数 平均最高本 平均升本支出 远见金币 回退轮 总轮数 1本 2本 3本 4本 5本 6本',
rounds:'组别 分组 回合 到达 平均本 战斗激活层 运营激活层 净增 奥术净增 远见金币 空弦中心 霍尔海雅中心 佩佩中心',
transfers:'组别 关卡 分组 干员 状态 分组到达 可用或获得 个人占比 局数 到达 击败 通过率 到达率 到达后胜率 伤害比例 平均秒 中位秒 前三占比',
paired:'模型A 模型B 关卡 分组 配对数 仅A胜 仅B胜 胜率差 下限 上限 均胜 用时差秒 禁用不匹配'}
const tips=['交战伤害与通关。按该关是否激活莱塔尼亚划分时，仅统计到达局。','仅统计激活时的永久层。全队取同一时点之和的最大值。无层数盟约只看激活率。','按实际扣血计算，召唤物归属主人，无法归属的伤害不分摊。','每局去重。任意途径获得和商店直购分列。','华法琳与阿米娅或适配的凛御银灰共同朝向中心。触发按中心实际产生的层数统计，前后各三轮取完整窗口。','按每局最高商店等级统计，远见金币不含折扣。','仅统计实际到达当回合的对局。','目标转职为维什戴尔、莫菲丝转奥术，荒芜拉普兰德转谢拉格，赤刃明霄陈转精准。分组互有重叠。','仅双方都击杀时计算用时差。胜率差和区间以百分点表示。']
const labels={all:'全部',ban:'禁莱',open:'莱可用',boss:'领袖',hidden:'隐秘核心',leithActive:'莱已激活',leithInactive:'莱未激活',arcaneOff:'奥术未激活',owned:'曾获得',on:'已上场',morph:'已转职',activated:'转职且激活',onWithoutActiveTransfer:'上场未达转职激活',true:'是',false:'否',True:'是',False:'否'}
function name(x){return labels[x]||String(x).replace('abyss-ark','压力 AlphaArk').replace('abyss-','压力 W').replace('solo20-','单人20 W').replace('banned/','禁用 ').replace('arcane','奥术 ').replace('/battle','/战斗').replace('/economy','/运营').replace('/all','/总计')}
function pct(x){return x===''?'—':(+x*100).toFixed(2)+'%'}
function fmt(k,x){if(!x)return '—';if(['ciLow','ciHigh','winDiff'].includes(k))return (+x*100).toFixed(2)+' pp';if(/rate|share|damage|conditionalWin|fieldGivenObtained/i.test(k))return pct(x);return isNaN(+x)?name(x):Number.isInteger(+x)?+x:(+x).toFixed(2)}
function select(values,fn){let s=document.createElement('select');for(let v of values)s.add(new Option(name(v),v));s.onchange=fn;return s}
function overview(){let g=$('group').value,o=db.outcomes.filter(x=>x.group===g),h='<table><tr><th>模型</th><th>局数</th>'+['领袖','核心'].map(k=>['到达','击败','通过率','伤害','秒'].map(t=>'<th>'+k+t+'</th>').join('')).join('')+'</tr>'
for(let x of o.filter(x=>x.stage==='boss').sort((a,b)=>a.run.localeCompare(b.run))){let y=o.find(z=>z.run===x.run&&z.stage==='hidden');h+='<tr><td>'+name(x.run)+'</td><td>'+x.games+'</td>'+[x,y].map(t=>'<td>'+t.reached+'</td><td>'+t.won+'</td><td class="bar big" style="--x:'+pct(t.winRate)+'">'+pct(t.winRate)+'</td><td>'+pct(t.damage)+'</td><td>'+fmt('seconds',t.seconds)+'</td>').join('')+'</tr>'}
$('overview').innerHTML=h+'</table>'; $('lead').innerHTML=db.paired.filter(x=>x.group===g&&x.stage==='hidden'&&x.B==='abyss-ark').map(x=>name(x.A)+' 对 AlphaArk　<b>'+fmt('winDiff',x.winDiff)+'</b>　[ '+fmt('ciLow',x.ciLow)+'，'+fmt('ciHigh',x.ciHigh)+' ]').join('<br>')}
$('group').replaceWith(Object.assign(select(['all','ban','open'],overview),{id:'group'}));overview()
function tab(k,i){[...$('tabs').children].forEach((b,j)=>b.className=i===j?'on':'');$('guide').textContent=tips[i];let rows=db[k],keys=Object.keys(rows[0]),filters={},sort=null,dir=-1,box=$('filters');box.replaceChildren()
function render(){let a=rows.filter(x=>Object.entries(filters).every(([f,s])=>!s.value||x[f]===s.value)&&Object.values(x).some(v=>name(v).toLowerCase().includes(q.value.toLowerCase())))
if(sort)a.sort((x,y)=>x[sort]===''?1:y[sort]===''?-1:dir*(isNaN(+x[sort])?x[sort].localeCompare(y[sort]):x[sort]-y[sort]))
$('count').textContent=a.length+' 条记录';$('grid').innerHTML='<table><thead><tr>'+cols[k].split(' ').map((c,j)=>'<th>'+c+(keys[j]===sort?(dir>0?' ↑':' ↓'):'')+'</th>').join('')+'</tr></thead><tbody>'+a.map(x=>'<tr>'+keys.map(f=>'<td>'+fmt(f,x[f])+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
$('grid').querySelectorAll('th').forEach((el,j)=>el.onclick=()=>{dir=sort===keys[j]?-dir:-1;sort=keys[j];render()})}
for(let f of ['run','A','B','stage','group','restriction','condition','center'])if(keys.includes(f)){let s=select([...new Set(rows.map(x=>x[f]))],render);s.add(new Option('不限'+cols[k].split(' ')[keys.indexOf(f)],''),0);s.value=['group','restriction'].includes(f)?'all':'';filters[f]=s;box.append(s)}
let q=document.createElement('input');q.placeholder='搜索当前表';q.oninput=render;box.append(q);render()}
Object.keys(cols).forEach((k,i)=>{let b=document.createElement('button');b.textContent=['战绩','盟约峰值','输出排名','干员使用','四合院','经济','逐回合','助战转职','配对差异'][i];b.onclick=()=>tab(k,i);$('tabs').append(b)});tab('peaks',1)
</script></html>"""
(D/'comparison.html').write_text(html.replace('STYLE',style).replace('DATA',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf8')

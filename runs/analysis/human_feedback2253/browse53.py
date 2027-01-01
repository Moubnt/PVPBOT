from pathlib import Path
import json,csv
T=Path(__file__).resolve().parent
D=T/'review'
x=list(csv.DictReader((D/'turns.csv').open(encoding='utf-8-sig')))
lib=json.loads((T/'directions/selection53.json').read_bytes())
keys={(z['game'],str(z['sample'])) for z in lib['selected']}
extra={(z['game'],z['side'],str(z['light'])):z for z in (json.loads(l)for l in (D/'lights.jsonl').open(encoding='utf8'))if z['turned']and z['valid']}
assert len(x)==len(extra)==2302
data=[]
for v in x:
 z=extra[v['game'],v['side'],v['light']]
 loc=z['local']; test=v['side']=='human' and z['reset'] and z['prior']==27032210 and bool(z['roll'])
 use=(v['game'],v['input_sample'])in keys and v['side']=='human'
 data.append([v['run'].replace('human_restart_v','V'),v['round'],v['side'],v['prior'],v['guard_direction'],v['guard_distance'],v['own_back_cm'],v['heading_change'],v['light'],v['call'],v['alignment'],loc['dealt'],loc['taken'],test,use,v['guard'],v['click'],v['click_to_active_ms'],v['game'],v['host_contact']])
assert sum(x[13] for x in data)==127 and sum(x[9]=='verified_recovery' and x[13] for x in data)==37
s='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V2253 · 小扭头实战复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#192d32;background:#f4f6f2;font:15px/1.6 "Microsoft YaHei",sans-serif}main{max-width:1300px;padding:28px 4%;margin:auto}small{color:#246355;letter-spacing:.12em;font-weight:bold}h1{font-size:29px;margin:6px 0}p{margin:5px 0 18px;color:#466061}button,select,input{font:inherit;color:inherit;padding:7px 12px;border-radius:6px;border:1px solid #cad7cf;background:white;cursor:pointer}button:hover,button.on{color:#fff;background:#165d54}nav{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:14px}input{width:175px}section{display:flex;flex-wrap:wrap;gap:20px;padding:14px 20px;align-items:baseline;background:#173d40;color:#f9f9ed;border-radius:9px}strong{font-size:22px;color:#a8efcb}article{margin:16px 0;border-radius:7px;overflow:auto;background:#fff;max-height:58vh}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px;border-bottom:1px solid #e6ece7}td:first-child,th:first-child{text-align:left}th{position:sticky;top:0;background:#e5ede7}tbody tr{cursor:pointer}tbody tr:hover,tr.focus{background:#eef7eb}.bad{color:#aa4731}.good{color:#06704d;font-weight:600}aside{padding:13px;background:#fff3db;border-left:4px solid #c68129;margin:12px 0;border-radius:5px;overflow-wrap:anywhere}footer{font-size:13px;color:#4d6563}</style>
<main><small>V2253　/　双端实战记录</small><h1>小扭头如何接上普通轻一</h1>
<p>先对比第四局与第六局。两次都向右后转，后移约 44 厘米，结局相反。点选任意行可查看按键和接触顺序。</p>
<nav id="tabs"></nav><nav><select id="who" aria-label="选手"><option value="">双方</option><option value="human">真人</option><option value="model">模型</option></select>
<select id="move" aria-label="上一招"><option value="">所有起手</option></select><select id="out" aria-label="结果"><option value="">所有结果</option></select><input id="q" placeholder="搜版本、局号或轻一序号" aria-label="搜索"><button id="clear">重置</button></nav><section id="metrics"></section><aside id="detail"></aside>
<article><table><thead><tr>'''+''.join('<th>'+k+'</th>' for k in ['对局 / 选手','上一招','方向','距离 m','转角 °','后移 cm','轻一序号','打出 / 承伤','结果','动作校准'])+'''</tr></thead><tbody id="body"></tbody></table></article>
<footer>方向和距离取防御层出现时的记录。转角为实际朝向变化，后移为角色自身投影。★ 表示入选方向示范。五条新增示范中，V2225 的一条早于本表覆盖期，另四条可在表中查询。轨迹相近只表示关键动作、位移和转向通过复核。每段的短窗可能重叠，不能按行累加作比赛伤害。序号属于各自设备，不能跨端相减。<br>数据范围为 V2231b 至 V2252 的 258 局。未满足扭头筛选条件的攻击以及仅做防御未出轻一的片段另存。更多细节见同目录报告。</footer></main>
<script id="data" type="application/json">'''+json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')+'''</script>
<script>
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),
 names={27032000:'轻一',27032010:'轻二',27032020:'轻三',27032210:'跑重',27032300:'滚攻',27032200:'跑轻',27110:'前滚',27111:'翻滚 27111',27112:'翻滚 27112',27113:'翻滚 27113'},
 calls={verified_recovery:'后摇命中已核',recovery_check:'后摇待核',exchange:'双方换血',took_damage:'单向承伤',dealt_other:'其他命中',no_damage:'双方无伤',incomplete:'证据不足'},
 align={observe:'仅观察',confirmed:'轨迹相近',no_reference:'无参照',time_mismatch:'时序有差',trajectory_mismatch:'位移或角度有差',short_movement:'短移待核'},
 tabs=['第四局和第六局','跑重扭头遇滚攻','本组六局','已核后摇命中','全部扭头'];
let mode=0;
const fmt=x=>x===''?'—':Number(x).toFixed(2), val=x=>x||'—';
for(const [sel,obj] of [['move',names],['out',calls]])for(const [k,v]of Object.entries(obj))$(sel).add(new Option(v,k))
function show(z,row){document.querySelectorAll('tr.focus').forEach(e=>e.className='');if(row)row.className='focus';
$('detail').textContent=z?z[18]+'　防御层 '+val(z[15])+'　轻击按键邻近序号 '+val(z[16])+'　轻一起手 '+z[8]+'　主机接触 '+val(z[19])+(z[17]!==''?'　轻击按键相对滚攻首次可见判定提前 '+Number(z[17]).toFixed(1)+' ms':''):'没有符合条件的片段'}
function draw(){
const q=$('q').value.toLowerCase().trim(),rs=data.filter(z=>{
const last=z[0].startsWith('V2252');
return [last&&z[2]==='human'&&['7921','12034'].includes(z[8]),z[13],last,z[9]==='verified_recovery',true][mode]&&[['who',2],['move',3],['out',9]].every(([i,n])=>!$(i).value||$(i).value===z[n])&&[z[0],z[8],z[18]].join(' ').toLowerCase().includes(q)})
$('metrics').innerHTML=[['片段',rs.length],['已核后摇命中',rs.filter(z=>z[9]==='verified_recovery').length],['单向承伤',rs.filter(z=>z[9]==='took_damage').length],['轨迹相近',rs.filter(z=>z[10]==='confirmed').length]].map(([a,b])=>'<span>'+a+'　<strong>'+b+'</strong></span>').join('')
const body=$('body');body.replaceChildren()
for(const z of rs){const row=body.insertRow(),cs=[z[0].replace('_next_v',' · ')+' 第'+z[1]+'局 '+(z[2]==='human'?'你':'模型'), names[z[3]]||val(z[3]),val(z[4]),fmt(z[5]),fmt(z[7]),fmt(z[6]),z[8]+(z[14]?' ★':''),z[9]==='incomplete'?'—':z[11]+' / '+z[12],calls[z[9]],align[z[10]]];for(const v of cs)row.insertCell().textContent=v;row.cells[8].className=z[9]==='verified_recovery'?'good':z[9]==='took_damage'?'bad':'';row.onclick=()=>show(z,row)}
show(rs[0],body.firstElementChild);$('body').closest('article').scrollTop=0
}
function reset(i){mode=i;for(const id of ['q','who','move','out'])$(id).value='';Array.from($('tabs').children).forEach((e,j)=>e.className=j===mode?'on':'');draw()}
tabs.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s;b.onclick=()=>reset(i);$('tabs').append(b)})
$('clear').onclick=()=>reset(0);for(const id of ['q','who','move','out'])$(id).oninput=draw;reset(0)
</script></html>'''
(D/'实战复盘.html').write_text(s,encoding='utf8')
print(len(x),sum(v[14]for v in data))

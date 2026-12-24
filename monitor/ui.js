'use strict';
const $=id=>document.getElementById(id), txt=(id,v)=>$(id).textContent=v;
const fmt=(n,d=0)=>n==null?'—':n.toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:d});
const clock=t=>new Date(t*1000).toTimeString().slice(0,8);
const total=(xs,k)=>xs.reduce((a,x)=>a+x[k],0);
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let session=sessionStorage.qmon||'',range=300,last,busy=false;
function clearSession(){
 $('powerDialog').close();liveState=null;session='';sessionStorage.removeItem('qmon');last=null;
 $('board').hidden=true;$('entry').hidden=false;
}
$('login').onsubmit=async e=>{
 e.preventDefault();txt('error','');
 try{
  const k=$('key').value.trim();$('key').value='';
  const r=await fetch('/login',{method:'POST',headers:{Authorization:'Bearer '+k}});
  if(!r.ok){txt('error','密钥无效或无访问权限');return}
  session=sessionStorage.qmon=(await r.json()).session;poll()
 }catch{txt('error','无法连接监控服务')}
};
$('logout').onclick=async()=>{
 const token=session;clearSession();
 try{await fetch('/logout',{method:'POST',headers:{'X-Session':token}})}finally{location.reload()}
};
async function poll(){
 if(!session||busy)return;
 busy=true;const token=session;
 try{
  const r=await fetch('/api/stats',{headers:{'X-Session':token}});
  if(token!==session)return;
  if(r.status===401){clearSession();txt('error','会话已过期，请重新登录');return}
  if(!r.ok)throw Error();
  last=await r.json();if(token!==session)return;
  $('entry').hidden=true;$('board').hidden=false;$('warn').hidden=true;render(last)
 }catch(e){$('warn').hidden=false;txt('error','连接中断，正在重试');console.error(e)}
 finally{busy=false}
}
const bar=(id,pct)=>$(id).innerHTML='<i style="width:'+Math.min(100,pct||0)+'%"></i>';
const metric=(id,n,unit,d=1)=>$(id).innerHTML=fmt(n,d)+'<span>'+unit+'</span>';
const icons=[
 'M3 7h5m8 0h5M3 17h5m8 0h5M8 3v8h8V3zM8 13v8h8v-8z',
 'M3 6h18v11H3zM7 10v3m5-3v3m5-3v3M6 17v3m4-3v3m4-3v3m4-3v3',
 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3M9 19v3m6-3v3',
 'M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5',
 'M14 2 4 14h7l-1 8 10-12h-7z'
];
document.querySelectorAll('.tiles article>label').forEach((el,i)=>{
 el.insertAdjacentHTML('afterbegin',`<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[i]}"/></svg>`)
});
const defaults={idle:25,other:55,eff:90};
let params={...defaults};
try{const saved=JSON.parse(localStorage.qmonPower||'{}');for(const k of Object.keys(params))if(Number.isFinite(saved[k])&&saved[k]>=+$(k).min&&saved[k]<=+$(k).max)params[k]=saved[k]}catch{}
const formValues=p=>Object.keys(defaults).forEach(k=>$(k).value=p[k]);
const colors=['#68adff','#63dfc1','#ac94f8','#f3b66b'];
function drawPower(s,p){
 const gpu=s.gpus.length===2?total(s.gpus,'power'):null;
 const available=gpu!==null&&s.cpuUtil!=null;
 const cpu=p.idle+(s.cpuLimit-p.idle)*s.cpuUtil/100;
 const dc=gpu+cpu+p.other,wall=available?dc/(p.eff/100):null;
 for(const id of ['power','powerBig'])metric(id,wall,'W',0);
 txt('watts',available?'GPU '+fmt(gpu)+' W · CPU 约 '+fmt(cpu)+' W':'等待完整采样');
 const values=[gpu,cpu,p.other,wall-dc];
 const bars=available?values.map((v,i)=>`<i style="background:${colors[i]};flex:${Math.max(0,v)}"></i>`).join(''):'';
 $('split').innerHTML=bars;$('bigSplit').innerHTML=bars;
 $('items').innerHTML=['双卡功耗 · 传感器','CPU 估算 · 负载 '+fmt(s.cpuUtil,1)+'%','主板、内存、硬盘及风扇','电源转换损耗'].map((n,i)=>`<div class="line"><i style="background:${colors[i]}"></i>${n}<span class="spacer"></span><b>${available?fmt(values[i],1)+' W':'—'}</b></div>`).join('');
 txt('method','CPU 按负载在空闲功率与 '+fmt(s.cpuLimit)+' W 长期功率限制之间线性估算。显卡、CPU 和其他硬件功率相加后除以电源效率，得到预计插座功率。实际用电以功率计为准。');
}
function draft(){
 const p={};
 for(const k of Object.keys(defaults)){
  if(!$(k).checkValidity()||!$(k).value)return null;
  p[k]=+$(k).value;
 }
 return p
}
$('more').onclick=()=>{formValues(params);drawPower(last,params);$('powerDialog').showModal()};
$('close').onclick=()=>$('powerDialog').close();
$('powerDialog').onclose=()=>{if(last)drawPower(last,params)};
for(const k of Object.keys(defaults)){
 $(k).required=true;$(k).step='any';
 $(k).oninput=()=>{const p=draft();if(p)drawPower(last,p)}
}
$('reset').onclick=()=>{formValues(defaults);drawPower(last,defaults)};
$('save').onclick=()=>{
 if(!draft()){for(const k of Object.keys(defaults))if(!$(k).reportValidity())break;return}
 params=draft();localStorage.qmonPower=JSON.stringify(params);$('powerDialog').close()
};

let liveBusy=false,liveTimer,liveState,liveSeen=0;
function streamRow(r,finished=false){
 const pre=r.phase==='prefill',gen=r.phase==='decode';
 const phase={pending:'接收中',queue:'排队',prefill:'Prefill',decode:'输出',sending:'回传中',done:'已完成'}[r.phase]||'待确认';
 const speed=(x,d)=>x==null?'—':fmt(x,d)+' tok/s';
 const stage=pre?fmt(r.read)+' / '+fmt(r.prompt)+' 输入':gen||finished?fmt(r.output)+' tokens':r.phase==='queue'?fmt(r.prompt)+' 输入':'';
 const rate=pre?speed(r.prefill,0):gen?speed(r.decode,1):'';
 const cached=r.cached?' · 缓存 '+fmt(r.cached):'';
 const extra=finished?'Prefill '+speed(r.prefill,0)+' · 输出 '+speed(r.decode,1):gen&&r.prefill!=null?'Prefill '+speed(r.prefill,0):'';
 return `<div class="lane ${r.phase}"><span class="seq">#${esc(r.id)}</span><span class="phase">${phase}</span><b>${rate}</b><span class="amount">${stage}</span><span class="elapsed">${finished?r.ago+' 秒前':fmt(r.elapsed,1)+' s'}</span>${extra||cached?'<div class="extra">'+extra+(pre||gen||finished?cached:'')+'</div>':''}${pre&&r.prompt?'<div class="preprogress"><i style="width:'+Math.min(100,100*r.read/r.prompt)+'%"></i></div>':''}</div>`
}
function updateLive(l){
 if(!last||!l)return;
 liveState=l;
 const limit=l.limit||last.limit;
 metric('running',l.running,'/ '+fmt(limit)+' 执行中',0);
 txt('queue','在途 '+l.inflight+' · 排队 '+l.queue+' · 近 1 分钟峰值 '+l.peak);
 $('slots').innerHTML=Array.from({length:limit||0},(_,i)=>'<i class="'+(i<l.running?'busy':'')+'"></i>').join('');
 const summaries=new Map(last.keys.map(k=>[k.name,k]));
 $('rows').innerHTML=l.keys.map(k=>{
  const v=summaries.get(k.name);
  if(!v)return '';
  const pending=k.streams.filter(x=>x.phase==='pending').length;
  const badges=[k.queued?k.queued+' 排队':'',pending?pending+' 接收':'',k.active?k.active+' 在途':''].filter(Boolean).join(' · ');
  const recent=k.streams.length?[]:k.recent.slice(0,1);
  const lanes=k.streams.map(s=>streamRow(s)).join('')||recent.map(s=>streamRow(s,true)).join('')||'<span class="idle">空闲</span>';
  return `<tr><td><span class="keychip">${esc(k.name)}</span></td><td><b class="runCount">${k.running}</b><small>${badges}</small></td><td class="streams">${lanes}</td>${[v.parts[0],v.parts[1],v.day,v.month].map(n=>'<td>'+fmt(n)+'</td>').join('')}</tr>`
 }).join('');
}
async function pollLive(){
 if(!session||!last||liveBusy)return;
 liveBusy=true;const token=session;
 try{
  const res=await fetch('/api/live',{headers:{'X-Session':token},signal:AbortSignal.timeout(2500)});
  if(!res.ok)throw Error();
  const l=await res.json();
  if(token===session&&last){updateLive(l);liveSeen=Date.now();$('liveLabel').textContent='实时并发 · 0.4 秒'}
 }catch{if(Date.now()-liveSeen>2500)$('liveLabel').textContent='实时数据延迟'}
 finally{liveBusy=false}
}
setInterval(pollLive,400);

function render(s){
 drawPower(s,$('powerDialog').open?(draft()||params):params);
 txt('time',clock(s.ts)+' 更新');txt('model',s.model);
 txt('status',s.online?'在线':'离线');$('status').className=s.online?'live':'';
 metric('ram',s.ram,'GiB');txt('host','主机总内存 '+fmt(s.ramTotal,1)+' GiB');bar('ramBar',100*s.ram/s.ramTotal);
 const g=s.gpus,v=total(g,'model'),cap=total(g,'total');
 metric('vram',g.length?v:null,'GiB');txt('cards','总显存 '+fmt(cap)+' GiB');bar('vramBar',100*v/cap);
 const day=total(s.keys,'day'),input=s.keys.reduce((n,x)=>n+x.parts[0],0);
 txt('today',fmt(day));txt('month','本月 '+fmt(total(s.keys,'month')));
 $('mix').innerHTML=day?'<i style="width:'+100*input/day+'%"></i><i style="flex:1"></i>':'';
 txt('gpuCount',g.length?g.length+' 张显卡':'采样不可用');
 $('gpu').innerHTML=g.map(x=>`<div class="device"><div class="gpuTitle"><span class="index">GPU ${esc(x.id)}</span>${esc(x.name.replace('NVIDIA ',''))}</div>
 <div class="values"><span>利用率 <b>${x.util}%</b></span><span>温度 <b class="${x.temp>=80?'hot':''}">${x.temp} °C</b></span><span>功耗 <b>${fmt(x.power)} W</b></span></div>
 <div class="values"><span>显存 <b>${fmt(x.used,1)} / ${fmt(x.total)} GiB</b></span><span>模型 <b>${fmt(x.model,1)} GiB</b></span></div>
 <div class="bar purple"><i style="width:${100*x.used/x.total}%"></i></div></div>`).join('');
 if(!liveState||Date.now()-liveSeen>1800)updateLive(s.live);else updateLive(liveState);
 txt('since','开始计量　'+new Date(s.since*1000).toLocaleString('sv-SE'));
 const miss=s.keys.reduce((a,k)=>a+k.parts[4],0);
 txt('note','计量端口 8080 与 8081 · 服务器本地时间 · 每月 1 日起累计'+(miss?' · 本月 '+miss+' 次响应计量不完整':''));
 plot()
}
const series=[['decode','Decode','#58e2c0'],['prefill','Prefill','#b497ff']];
$('plots').innerHTML=series.map(([key,label,c])=>`<div><div class="plothead"><span class="name" style="color:${c}">${label}</span><b id="${key}"></b><small id="${key}Peak"></small></div><div class="plot"><canvas id="${key}Graph"></canvas><div class="tip" hidden></div></div></div>`).join('');
function plot(){
 if(!last)return;
 const end=last.ts,start=end-range,data=last.history.filter(p=>p.t>=start);
 for(const [key,label,color] of series){
  const peak=Math.max(0,...data.map(p=>p[key]||0)),max=peak*1.12||1;
  metric(key,last[key],'tok/s');txt(key+'Peak','峰值 '+fmt(peak,1));
  const el=$(key+'Graph'),ctx=el.getContext('2d'),dpr=devicePixelRatio||1;
  const w=el.clientWidth,h=el.clientHeight,y0=h-22;
  el.width=w*dpr;el.height=h*dpr;ctx.scale(dpr,dpr);
  ctx.strokeStyle='#293545';ctx.lineWidth=1;ctx.beginPath();
  for(let i=0;i<3;i++){let y=6+(y0-6)*i/2;ctx.moveTo(0,y);ctx.lineTo(w,y)}ctx.stroke();
  ctx.fillStyle='#8496ad';ctx.font='11px monospace';
  const ticks=w<450?3:5;
  for(let i=0;i<ticks;i++){
   ctx.textAlign=i===0?'left':i===ticks-1?'right':'center';ctx.fillText(clock(start+i*range/(ticks-1)),i*w/(ticks-1),h-4)
  }
  const x=p=>w*(p.t-start)/range,y=p=>y0-(y0-5)*p[key]/max;
  let fill=ctx.createLinearGradient(0,0,0,y0);fill.addColorStop(0,color+'55');fill.addColorStop(1,color+'05');
  let first=null,prev=null;
  function finish(){if(!prev)return;ctx.strokeStyle=color;ctx.lineWidth=1.8;ctx.stroke();ctx.lineTo(x(prev),y0);ctx.lineTo(x(first),y0);ctx.closePath();ctx.fillStyle=fill;ctx.fill();prev=null}
  for(const p of data){
   if(p[key]==null){finish();continue}
   if(!prev){first=p;ctx.beginPath();ctx.moveTo(x(p),y(p))}else ctx.lineTo(x(p),y(p));prev=p
  }
  if(prev){const a=x(prev),b=y(prev);finish();ctx.beginPath();ctx.arc(a,b,3,0,Math.PI*2);ctx.fillStyle=color;ctx.fill()}
  const tip=el.nextElementSibling;
  el.onpointermove=e=>{
   const p=data.find(t=>Math.abs(x(t)-e.offsetX)<w*1.15/range);
   tip.hidden=!p;if(p){tip.style.left=Math.max(0,Math.min(w-165,e.offsetX+5))+'px';tip.textContent=clock(p.t)+'  '+fmt(p[key],1)+' tok/s'}
  };el.onpointerleave=()=>tip.hidden=true
 }
}
$('ranges').onclick=e=>{if(!e.target.dataset.s)return;range=Number(e.target.dataset.s);for(let b of $('ranges').children)b.classList.toggle('on',b===e.target);plot()};
window.onresize=plot;poll();setInterval(poll,2000);

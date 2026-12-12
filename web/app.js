const $ = id => document.getElementById(id)
const text = (id,s) => $(id).textContent=s
const pct = n => (100*n).toFixed(1)+'%'
const names = {baseline:'Constant',tree:'Decision tree',ridge:'Ridge',linear:'Linear regression',logistic:'Logistic regression',histgb:'Histogram boosting',adaboost:'AdaBoost'}
const fields=['driver_sessions','driver_mean_kwh','driver_long_rate','driver_mean_minutes','driver_last_kwh','local_driver']
let info,records,version=0,active=0
function fail(e){text('error',e.message);$('error').hidden=false}
window.onunhandledrejection=e=>fail(e.reason)
function options(id,values,format=x=>x){$(id).replaceChildren(...values.map(v=>new Option(format(v),v)))}
function values(ids){return Object.fromEntries(ids.map(k=>[k,$(k).value]))}
function choices(){return {...values(['energy','long_stay']),threshold:$('threshold').value/100}}
async function api(route,body){
 $('error').hidden=true
 const r=await fetch('/api/'+route,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
 const data=await r.json()
 if(!r.ok)throw Error(data.error)
 return data
}
function table(headers,rows){
 const t=document.createElement('table')
 for(const [i,row] of [headers,...rows].entries()){
  const tr=t.insertRow()
  for(const v of row){const c=document.createElement(i?'td':'th'); c.textContent=v; tr.append(c)}
 }
 return t
}
async function forecast(e){
 e?.preventDefault()
 const v=++version
 const row=values(['start_local','station','port_type','port_number','plug_type','latitude','longitude',...fields])
 text('why','')
 const score=info.scores.find(x=>x.period===2019&&x.task==='energy'&&x.model===choices().energy)
 text('mae',names[score.model]+' averaged '+score.mae.toFixed(2)+' kWh absolute error on 2019 sessions. Actual demand also depends on battery state and driver plans.')
 text('kwh','—');text('chance','');text('label','Check session inputs');text('notes','');$('bar').style.width='0%'
 const data=await api('predict',{...choices(),rows:[row]})
 if(v!==version)return
 const a=data.results[0]
 if(a.error){text('notes',a.error);return}
 text('kwh',a.energy_kwh.toFixed(2)+' kWh')
 text('label',a.long_stay?'Over two hours':'Two hours or less')
 text('chance',pct(a.probability)+' chance of staying over two hours')
 $('bar').style.width=pct(a.probability);text('notes',a.notes)
 if(data.explanation){
  const list=document.createElement('ul')
  for(const [k,v] of Object.entries(data.explanation.factors)){
   const li=document.createElement('li')
   li.textContent=k.replaceAll('_',' ')+' '+(v>=0?'+':'')+v.toFixed(3);list.append(li)
  }
  text('why','Top 3 factors · change in log-odds from the training mean')
  $('why').append(list)
 }else{text('why','Select Logistic regression for a signed explanation.')}
}
function clearBatch(){text('counts','');records=null;$('save').disabled=true;$('batch').replaceChildren()}
async function batch(input){
 clearBatch()
 const v=++version
 const result=await api('predict',{...choices(),...input})
 if(v!==version)return
 records=result
 text('counts',result.total+' rows · '+result.passed+' passed · '+result.failed+' failed')
 $('batch').append(table(['Row','Energy (kWh)','Long stay','Probability','Input checks'],result.results.map(r=>[r.row,r.energy_kwh??'—',r.error?'—':r.long_stay?'Yes':'No',r.error?'—':pct(r.probability),r.error||r.notes||'OK'])))
 $('save').disabled=false
}
function save(){
 const rows=[[...records.headers,'row','energy_kwh','probability','long_stay','warnings','error','energy_model','classifier','threshold'],...records.results.map((r,i)=>[...records.cells[i],r.row,r.energy_kwh,r.probability,r.long_stay,r.notes,r.error,records.models.energy,records.models.long_stay,records.threshold])]
 function quote(x){
  let value=String(x??'')
  if(/^\s*[=+@-]/.test(value)&&!Number.isFinite(Number(value)))value="'"+value
  return '"'+value.replaceAll('"','""')+'"'
 }
 const data='\uFEFF'+rows.map(row=>row.map(quote).join(',')).join('\r\n')
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([data],{type:'text/csv'}));a.download='forecasts.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
async function compare(){
 const v=++version
 const rows=info.scores.filter(x=>x.period==$('period').value)
 const tables=['energy','long_stay'].map((task,i)=>{
 const metrics=i?['accuracy','f1','auc']:['mae','rmse','r2']
 return table([i?'Long stay':'Energy',...metrics.map(s=>s.toUpperCase())],rows.filter(r=>r.task===task).map(r=>[names[r.model]+(info.winners[task]===r.model?' ★':''),...metrics.map(k=>r[k].toFixed(3))]))
 })
 $('scores').replaceChildren(...tables)
 const d=await api('threshold',choices())
 if(v!==version)return
 text('tname',names[choices().long_stay]+' at '+$('cut').value)
 const summary=document.createElement('strong')
 summary.textContent='Precision '+pct(d.precision)+' · Recall '+pct(d.recall)
 $('matrix').replaceChildren(summary,table(['Actual ↓','Predicted short','Predicted long'],[['≤ 2 hours',d.tn,d.fp],['> 2 hours',d.fn,d.tp]]))
}
function profiles(){
 const name=$('method').value
 $('clusterTable').replaceChildren(table(['Group','Months','Starts / mo','Weekend','Morning','Afternoon','Evening','Level 2'],info.clusters[name].map((r,i)=>[name==="k-means++"?i+" · "+info.cluster_names[i]:i,r.count,Math.round(r.sessions),...info.profile_fields.slice(1).map(k=>pct(r[k]))])))
 $('assign').hidden=name!=='k-means++';text('assigned','')
}
async function assign(e){
 e.preventDefault();text('assigned','')
 const r=await api('cluster',{profile:values(info.profile_fields)})
 text('assigned','Closest K-means group '+r.cluster+' · '+info.cluster_names[r.cluster])
}
function coordinates(){for(const [k,v] of Object.entries(info.stations[$('station').value]))$(k).value=v}
function refresh(){
 ++version
 $('error').hidden=true
 text('cut',$('threshold').value+'%')
 if(active===0)forecast()
 if(active===2)compare()
}
function show(i){
 active=i
 document.querySelectorAll('section').forEach((s,j)=>s.hidden=j!==i)
 document.querySelectorAll('nav button').forEach((s,j)=>s.classList.toggle('active',j===i))
 $('choices').hidden=i>2;refresh()
}
async function start(){
 info=await api('overview')
 $('threshold').value=Math.round(info.threshold*100)
 text('fixed',$('threshold').value+'%')
 const labels=['Earlier sessions','Mean energy (kWh)','Long-stay rate (0–1)','Mean minutes','Last energy (kWh)','Local ZIP match (0–1)']
 fields.forEach((k,i)=>{
  const l=document.createElement('label'),n=document.createElement('input')
  l.textContent=labels[i]
  Object.assign(n,{id:k,type:'number',min:0,step:i?'any':'1',placeholder:'Optional'})
  if([1,4].includes(i))n.max=200
  if([2,5].includes(i))n.max=1
  l.append(n);$('history').append(l)
 })
 $('shift').append(table(['Validation choice','2019','2020','Change'],Object.keys(info.winners).map(task=>{
  const metric=task==='energy'?'mae':'auc'
  const [a,b]=[2019,2020].map(year=>info.scores.find(r=>r.period===year&&r.task===task&&r.model===info.winners[task])[metric])
  return [names[info.winners[task]]+' · '+metric.toUpperCase(),a.toFixed(3),b.toFixed(3),(b-a).toFixed(3)]
 })))
 $('drift').append(table(['Feature','PSI','Largest share change','Action'],info.drift.map(r=>[r.feature,r.psi.toFixed(3),pct(r.max_share_change),r.alert?'Review':'Monitor'])))
 for(const [id,choice] of Object.entries(info.winners)){
  options(id,info.scores.filter(r=>r.period===2019&&r.task===id).map(r=>r.model),x=>names[x]+(choice===x?' ★':''))
  $(id).value=choice
 }
 for(const id of ['station','port_type','port_number','plug_type']) options(id,info.known[id])
 $('port_type').value='Level 2';coordinates();$('station').onchange=coordinates
 $('entry').onsubmit=forecast
 $('entry').oninput=()=>{++version;text('why','');text('label','Press Estimate session');text('kwh','—');text('notes','');text('chance','');$('bar').style.width='0%'}
 $('choices').oninput=()=>{clearBatch();refresh()}
 $('sample').onclick=async()=>{ $('upload').value='';await batch({csv:await (await fetch('/sample.csv')).text()}) }
 $('upload').onchange=async e=>{const f=e.target.files[0];clearBatch();if(f){if(f.size>1000000)throw Error('CSV exceeds 1 MB');const bytes=new Uint8Array(await f.arrayBuffer());let raw='';for(let i=0;i<bytes.length;i+=16384)raw+=String.fromCharCode(...bytes.subarray(i,i+16384));await batch({csv_base64:btoa(raw)})}}
 $('save').onclick=save;$('period').onchange=compare
 options('method',Object.keys(info.clusters),x=>x==='k-means++'?'K-means++ · assign a new month':'Hierarchical · '+x)
 info.profile_fields.forEach((k,i)=>{
  const l=document.createElement('label');l.textContent=k.replaceAll('_',' ')+(i?' (0–1)':' (monthly)')
  const n=document.createElement('input');Object.assign(n,{type:'number',id:k,step:i?'any':'1',min:i?0:30,max:i?1:1000000,value:[120,.18,.52,.34,.1,1][i],required:true})
  l.append(n);$('assign').append(l)
 })
 const b=document.createElement('button');b.className='primary';b.textContent='Assign month →';$('assign').append(b)
 $('assign').onsubmit=assign;$('assign').oninput=()=>text('assigned','');$('method').onchange=profiles;profiles()
 options('chart',['Quality checks','Session volume','Arrival hours','Energy distribution','Busiest stations','Connection duration','Energy by weekday','Charging time and energy','Station arrival patterns','Driver history'])
 $('chart').onchange=()=>{$('figure').src='/charts/'+$('chart').selectedIndex;$('figure').alt=$('chart').value};$('chart').selectedIndex=2;$('chart').onchange()
 document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>show(i))
 show(0)
}
start()

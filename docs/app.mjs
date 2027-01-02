import {iterate,assignmentDetails,parsePoints,initialCentres,plotTransform} from './engine.mjs';
const datasets=[[[1,1],[1.2,1.1],[.8,.9],[5,5],[5.1,4.9],[4.9,5.2]],[[1,4],[2,3.7],[2.8,3],[3.2,2.7],[4.1,2],[5,1]]];let choice=0,custom=null,points=datasets[0],centres=initialCentres(points),round=0;const $=i=>document.getElementById(i),NS='http://www.w3.org/2000/svg',colors=['#2d558b','#bf602d'];
// Preserve entered coordinate precision; give small nonzero diagnostics a readable exponent.
const coordinate=v=>Number(v.toFixed(2))===v?v.toFixed(2):String(v);
const measure=(v,digits)=>v!==0&&Number(v.toFixed(digits))===0?v.toExponential(3):v.toFixed(digits);
function graph(name,attrs){let e=document.createElementNS(NS,name);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));return e}function plot(){const rows=assignmentDetails(points,centres,$('metric').value),labels=rows.map(r=>r.cluster);const svg=$('graph');svg.replaceChildren(graph('rect',{x:20,y:20,width:280,height:280,fill:'#fff',stroke:'#d4c6af'}));let xy=plotTransform([...points,...centres]);points.forEach((p,i)=>{let[x,y]=xy(p);svg.append(labels[i]===0?graph('circle',{cx:x,cy:y,r:7,fill:colors[0],stroke:'#263238'}):graph('polygon',{points:[x+','+(y-8),(x+8)+','+y,x+','+(y+8),(x-8)+','+y].join(' '),fill:colors[1],stroke:'#263238'}))});centres.forEach((p,i)=>{let[x,y]=xy(p);svg.append(graph('rect',{x:x-8,y:y-8,width:16,height:16,fill:'#fff',stroke:colors[i],'stroke-width':4}))});$('counts').replaceChildren(...[0,1].map(i=>{const row=document.createElement('tr');const a=document.createElement('td'),b=document.createElement('td');a.textContent=String(i+1);b.textContent=String(labels.filter(x=>x===i).length);row.append(a,b);return row}));$('pointRows').replaceChildren(...rows.map(r=>{const tr=document.createElement('tr');for(const v of [r.point,r.coordinates.map(coordinate).join(', '),r.cluster+1,measure(r.distance,3)]){const cell=document.createElement('td');cell.textContent=v;tr.append(cell)}return tr}));$('distanceTotal').textContent='Total assigned distance: '+measure(rows.reduce((sum,r)=>sum+r.distance,0),3);$('centres').textContent='Centres: '+centres.map(p=>'('+p.map(coordinate).join(', ')+')').join(' · ')}
function reset(){points=custom??datasets[choice];centres=initialCentres(points);round=0;$('status').textContent='Initial centres selected';plot()}function advance(){const result=iterate(points,centres,$('metric').value);centres=result.centres;round++;return result.shift}
$('step').onclick=()=>{const shift=advance();$('status').textContent='Iteration '+round+' — movement '+measure(shift,4);plot()};
const run=document.createElement('button');run.id='runStable';run.type='button';run.className='secondary';run.textContent='Run until stable';
$('step').parentElement.append(run);
run.onclick=()=>{
 let steps=0,shift;
 do{shift=advance();steps++}while(steps<100&&shift!==0);
 $('status').textContent='Iteration '+round+' — '+(shift===0?'centres unchanged after '+steps+' steps':'paused at 100-step limit; last movement '+measure(shift,4))+' (not an optimality guarantee).';plot();
};
const download=document.createElement('button');download.id='exportActive';download.type='button';download.className='secondary';download.textContent='Export active experiment (JSON)';
$('step').parentElement.append(download);
download.onclick=()=>{
 const metric=$('metric').value,assignments=assignmentDetails(points,centres,metric).map(r=>({...r,cluster:r.cluster+1}));
 const report={schema:'ml-work.clustering.v1',source:$('source').textContent,metric,iteration:round,centres:centres.map((coordinates,i)=>({cluster:i+1,coordinates})),assignments,totalAssignedDistance:assignments.reduce((sum,r)=>sum+r.distance,0),note:'Coordinates and assignments of the active experiment only. Sum of selected-metric distances is descriptive; mean updates are not guaranteed optimal for Manhattan or cosine.'};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));a.download='ml-work-clustering.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};$('reset').onclick=reset;$('metric').onchange=reset;$('dataset').onclick=()=>{custom=null;choice=1-choice;$('inputError').textContent='';$('source').textContent='Synthetic dataset '+(choice+1);reset()};
$('applyPoints').onclick=()=>{try{const parsed=parsePoints($('customPoints').value);custom=parsed;$('source').textContent='Custom input · '+parsed.length+' points';$('inputError').textContent='';reset()}catch(error){$('inputError').textContent=error.message;}};
reset();

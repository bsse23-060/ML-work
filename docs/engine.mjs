export function distance(a,b,metric){const d=a.map((v,i)=>v-b[i]);if(metric==='euclidean')return Math.hypot(...d);if(metric==='manhattan')return d.reduce((s,v)=>s+Math.abs(v),0);if(metric==='cosine'){const den=Math.hypot(...a)*Math.hypot(...b);return den===0?1:1-Math.max(-1,Math.min(1,a.reduce((s,v,i)=>s+v*b[i],0)/den))}throw Error('Unsupported metric')}
export function assign(points,centres,metric){return points.map(p=>centres.reduce((best,c,i)=>distance(p,c,metric)<distance(p,centres[best],metric)?i:best,0))}
export function iterate(points,centres,metric){const labels=assign(points,centres,metric);const next=centres.map((c,i)=>{let set=points.filter((_,j)=>labels[j]===i);return set.length?c.map((_,k)=>set.reduce((sum,p)=>sum+p[k],0)/set.length):c.slice()});return{labels,centres:next,shift:Math.hypot(...next.flatMap((p,i)=>p.map((v,k)=>v-centres[i][k])))}}

export function assignmentDetails(points,centres,metric){return assign(points,centres,metric).map((cluster,i)=>({point:i+1,coordinates:points[i].slice(),cluster,distance:distance(points[i],centres[cluster],metric)}))}

// A bounded local CSV input; no files are uploaded or retained.
export function parsePoints(text){
  if(typeof text!=='string'||text.length>16000)throw new TypeError('Input must be at most 16,000 characters.');
  const lines=text.trim().split(/\r?\n/).filter(line=>line.trim());
  if(lines[0]?.trim().toLowerCase().replace(/\s/g,'')==='x,y')lines.shift();
  if(lines.length<2||lines.length>100)throw new TypeError('Enter 2–100 coordinate pairs.');
  const points=lines.map((line,i)=>{
    const cols=line.split(',').map(v=>v.trim());
    if(cols.length!==2||cols.some(v=>!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(v)))throw new TypeError('Row '+(i+1)+': expected two numeric values separated by a comma.');
    const pair=cols.map(Number);
    if(pair.some(v=>!Number.isFinite(v)||Math.abs(v)>1e6))throw new TypeError('Row '+(i+1)+': values must be finite and within ±1,000,000.');
    return pair;
  });
  if(new Set(points.map(p=>p.join(','))).size<2)throw new TypeError('Enter at least two distinct points.');
  return points;
}
export function initialCentres(points){
  const first=points[0];
  return [first.slice(),points.reduce((best,p)=>distance(p,first,'euclidean')>distance(best,first,'euclidean')?p:best,first).slice()];
}
// Equal coordinate scale on both axes, including constant/negative values.
export function plotTransform(points, min=35, max=285){
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const x0=(Math.min(...xs)+Math.max(...xs))/2, y0=(Math.min(...ys)+Math.max(...ys))/2;
  const span=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys),1e-9);
  const mid=(min+max)/2,scale=(max-min)/span;
  return p=>[mid+(p[0]-x0)*scale,mid-(p[1]-y0)*scale];
}

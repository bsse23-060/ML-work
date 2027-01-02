// Normalize each vector before taking the dot product so tiny nonzero coordinates
// cannot underflow both the numerator and denominator to zero.
function unitVector(vector){
  const scale=Math.max(...vector.map(Math.abs));
  if(scale===0)return null;
  const scaled=vector.map(v=>v/scale),length=Math.hypot(...scaled);
  return scaled.map(v=>v/length);
}
export function distance(a,b,metric){
  if(metric==='cosine'){
    const u=unitVector(a),v=unitVector(b);
    return !u||!v?1:1-Math.max(-1,Math.min(1,u.reduce((s,x,i)=>s+x*v[i],0)));
  }
  const d=a.map((v,i)=>v-b[i]);
  if(metric==='euclidean')return Math.hypot(...d);
  if(metric==='manhattan')return d.reduce((s,v)=>s+Math.abs(v),0);
  throw Error('Unsupported metric');
}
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
  const lowX=Math.min(...xs),lowY=Math.min(...ys);
  const width=Math.max(...xs)-lowX,height=Math.max(...ys)-lowY;
  const span=Math.max(width,height),size=max-min,mid=(min+max)/2;
  if(span===0)return ()=>[mid,mid];
  // Divide before multiplying, avoiding both an arbitrary minimum span and
  // an overflowing pixel-per-unit scale for subnormal coordinate differences.
  return p=>[min+((p[0]-lowX)/span+(1-width/span)/2)*size,
             max-((p[1]-lowY)/span+(1-height/span)/2)*size];
}

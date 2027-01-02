import test from 'node:test';import assert from 'node:assert/strict';import {assignmentDetails,distance,iterate,parsePoints,initialCentres,plotTransform} from '../docs/engine.mjs';
test('point assignments expose metric-specific distances and keep source coordinates untouched',()=>{const pts=[[1,1],[2,2],[9,9]],centres=[[0,0],[10,10]];for(const metric of ['euclidean','manhattan','cosine']){const rows=assignmentDetails(pts,centres,metric);assert.equal(rows.length,3);assert.ok(rows.every(r=>Number.isFinite(r.distance)&&r.distance>=0));assert.notEqual(rows[0].coordinates,pts[0]);}assert.deepEqual(assignmentDetails(pts,centres,'manhattan').map(r=>[r.cluster,r.distance]),[[0,2],[0,4],[1,2]]);const next=iterate(pts,centres,'euclidean').centres;assert.deepEqual(next,[[1.5,1.5],[9,9]]);assert.deepEqual(pts,[[1,1],[2,2],[9,9]]);});

test('custom CSV accepts signed values and rejects malformed, duplicate-only and oversized input',()=>{
 const points=parsePoints('x,y\n-40, 100\n2e1, -3\n.4, 6');
 assert.deepEqual(points,[[-40,100],[20,-3],[.4,6]]);
 for(const bad of ['', '1,2', '1,2\n1,2','1,2\n3,NaN','1,2\n,3','1,2\n3,0x22','1,2\n3,1e9','1,2\n3,4,5',Array(101).fill('1,2').join('\n')])assert.throws(()=>parsePoints(bad),TypeError);
 assert.deepEqual(initialCentres([[0,0],[0,0],[10,1]]),[[0,0],[10,1]]);
});
test('clustering and equal-scale plot support negative and large-coordinate input',()=>{
 const pts=parsePoints('-500,200\n-400,300\n1000,-200\n1100,-100');
 const centres=initialCentres(pts);
 const next=iterate(pts,centres,'euclidean');
 assert.deepEqual(next.labels,[0,0,1,1]);
 assert.deepEqual(next.centres,[[-450,250],[1050,-150]]);
 const xy=plotTransform([...pts,...centres]);
 assert.ok(pts.flatMap(xy).every(v=>v>=35-1e-6&&v<=285+1e-6));
 assert.ok(plotTransform([[1,1],[1,1]])([1,1]).every(Number.isFinite));
});

test('cosine zero vectors, opposite directions, exact ties and empty clusters are deterministic',()=>{
 const points=[[0,0],[1,0],[-1,0],[2,0]], centres=[[1,0],[-1,0]];
 const details=assignmentDetails(points,centres,'cosine');
 assert.deepEqual(details.map(r=>[r.cluster,r.distance]),[[0,1],[0,0],[1,0],[0,0]]);
 const empty=iterate([[1,0],[2,0]],[[1,0],[2,0]],'cosine');
 assert.deepEqual(empty.labels,[0,0]);
 assert.deepEqual(empty.centres,[[1.5,0],[2,0]]);
 assert.deepEqual(assignmentDetails([[0,0]],[[-1,0],[1,0]],'euclidean').map(r=>r.cluster),[0]);
});

test('euclidean mean-update does not increase squared assignment error on signed custom inputs',()=>{
 // Independent squared-error oracle, rather than the displayed raw-distance diagnostic.
 const sse=(points,cs)=>points.reduce((sum,[x,y])=>sum+Math.min(...cs.map(([a,b])=>(x-a)**2+(y-b)**2)),0);
 let seed=147;
 const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%201-100;};
 for(let sample=0;sample<25;sample++){
  const points=parsePoints(Array.from({length:20},()=>next()+','+next()).join('\n'));
  let centres=initialCentres(points);
  for(let step=0;step<10;step++){
   const before=sse(points,centres);
   centres=iterate(points,centres,'euclidean').centres;
   assert.ok(sse(points,centres)<=before+1e-8,'sample '+sample+', iteration '+step);
  }
 }
});

test('active experiment export follows bounded run, reset and invalid-input preservation',async()=>{
 const fs=await import('node:fs');
 const mod=await import('../docs/engine.mjs');
 const source=fs.readFileSync(new URL('../docs/app.mjs',import.meta.url),'utf8').replace(/^import .*?;\n/,'');
 const elements=new Map(),blobs=[],downloads=[];
 class Element{
  constructor(){this.children=[];this.textContent='';this.value='';}
  append(...nodes){this.children.push(...nodes);for(const node of nodes)if(node.id)elements.set(node.id,node)}
  replaceChildren(...nodes){this.children=nodes}
  setAttribute(){}
  click(){if(this.download)downloads.push(this);else this.onclick?.()}
 }
 const get=id=>{if(!elements.has(id))elements.set(id,new Element);return elements.get(id)};
 get('metric').value='euclidean';get('source').textContent='Synthetic dataset 1';get('step').parentElement=new Element;
 const document={getElementById:get,createElement:()=>new Element,createElementNS:()=>new Element};
 const mockURL={createObjectURL(blob){blobs.push(blob);return String(blobs.length-1)},revokeObjectURL(){}};
 const boot=(engine)=>new Function('document','URL','setTimeout',...Object.keys(engine),source)(document,mockURL,()=>{},...Object.values(engine));
 boot(mod);
 get('customPoints').value='x,y\n-1,0\n1,0\n8,10\n9,10';get('applyPoints').click();
 get('runStable').click();assert.match(get('status').textContent,/centres unchanged/);
 const exported=async()=>{get('exportActive').click();return JSON.parse(await blobs[Number(downloads.at(-1).href)].text())};
 const result=await exported();assert.equal(result.assignments.length,4);assert.ok(result.iteration<=100);
 assert.deepEqual(result.centres.map(x=>x.coordinates),[[0,0],[8.5,10]]);
 assert.equal(result.totalAssignedDistance,3);
 get('customPoints').value='x,y\n1,2';get('applyPoints').click();
 assert.deepEqual(await exported(),result);
 get('reset').click();assert.equal((await exported()).iteration,0);
 // Force continuing movement to verify the UI stops even if a solver does not stabilize.
 elements.clear();get('metric').value='cosine';get('step').parentElement=new Element;
 let calls=0;boot({...mod,iterate:(points,centres)=>{calls++;return {centres,shift:1}}});
 get('runStable').click();assert.equal(calls,100);assert.match(get('status').textContent,/100-step limit/);
});


test('cosine distance stays scale-invariant even for subnormal inputs',()=>{
 const tiny=Number.MIN_VALUE;
 const data=parsePoints('1e-200,0\n-1e-200,0');
 assert.equal(distance(data[0],data[0],'cosine'),0);
 assert.equal(distance(data[0],data[1],'cosine'),2);
 assert.equal(distance([tiny,0],[0,tiny],'cosine'),1);
 assert.ok(Math.abs(distance([tiny,tiny],[tiny,0],'cosine')- (1-Math.SQRT1_2))<1e-15);
 assert.deepEqual(assignmentDetails(data,initialCentres(data),'cosine').map(r=>r.cluster),[0,1]);
 assert.equal(distance([0,0],[tiny,0],'cosine'),1);
});

test('plot expands arbitrarily small distinct spatial ranges without overflow',()=>{
 for(const data of [
  [[1e-200,0],[-1e-200,0]],
  [[0,0],[Number.MIN_VALUE,0]],
  [[1,1],[1+Number.EPSILON,1]]
 ]){
  const coords=data.map(plotTransform(data));
  assert.deepEqual(coords.map(p=>p[1]),[160,160]);
  assert.deepEqual(coords.map(p=>p[0]).sort((a,b)=>a-b),[35,285]);
 }
 assert.deepEqual(plotTransform([[0,0],[0,0]])([0,0]),[160,160]);
});

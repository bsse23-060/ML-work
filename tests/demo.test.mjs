import test from 'node:test';import assert from 'node:assert/strict';import {assignmentDetails,iterate,parsePoints,initialCentres,plotTransform} from '../docs/engine.mjs';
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

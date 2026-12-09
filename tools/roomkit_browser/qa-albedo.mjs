// Check baked colour atlases in the browser: every atlas decodes at its exported
// size, every baked mesh carries uv2 and textured materials, and screenshots are
// taken only after the atlases have loaded. Optional camera JSON entries
// ({name, position, target, fov, width, height}) give extra views to compare
// against native renders; visual comparison remains a separate inspection.
import {chromium} from 'playwright';
import {readFile, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const [html,out,cameraFile]=process.argv.slice(2),errors=[];
if(!html||!out)throw Error('Usage: node qa-albedo.mjs demo.html OUT_DIR [cameras.json]');
const cameras=cameraFile?JSON.parse(await readFile(cameraFile,'utf8')):[];
const browser=await chromium.launch({headless:true,args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1440,height:960}});
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(resolve(html)).href,{timeout:180000});
 await page.waitForFunction(()=>window.roomkitQA?.ready,{},{timeout:180000});
 const evidence=await page.evaluate(async()=>{
  const q=roomkitQA,d=ROOMKIT_SCENE;await q.albedoReady;
  const atlases=q.albedoAtlases.map((t,i)=>({index:i,loaded:[t.image?.naturalWidth||0,t.image?.naturalHeight||0],exported:[d.albedo_atlases[i].width,d.albedo_atlases[i].height],colorSpace:t.colorSpace,channel:t.channel}));
  let baked=0,withUv=0,textured=0,missing=[];
  for(const [i,record] of d.meshes.entries()){
   if(!record.albedo_uv)continue;baked++;
   const mesh=q.pickables.find(m=>m.name===record.name&&m.geometry.attributes.position.count===record.positions.length/3);
   if(!mesh){missing.push(record.name);continue;}
   const uv=mesh.geometry.attributes.uv2;if(uv&&uv.count===record.positions.length/3)withUv++;
   const mats=Array.isArray(mesh.material)?mesh.material:[mesh.material];
   const used=mesh.geometry.groups.length?mesh.geometry.groups.map(g=>mats[g.materialIndex]):[mats[0]];
   if(used.every(m=>m&&(m.map||m.emissiveMap||m.userData?.procedural)))textured++;else missing.push(record.name);
  }
  // Baked lighting: swap templates were never lit in place, so none may use an unlit (lit-atlas) material.
  const sources=new Set((d.tabletop?.supports||[]).flatMap(s=>s.source_ids));let templateMeshes=0;const unlitTemplates=[];
  for(const t of [...(d.tabletop?.templates||[]),...(d.chairs?.templates||[])]){if(sources.has(t.id)||!t.meshes)continue;
   for(const m of t.meshes){templateMeshes++;if(m.albedo_uv||m.groups.some(g=>d.materials[g.material]?.unlit))unlitTemplates.push(t.id+'/'+m.name);}}
  return {atlases,baked,withUv,textured,missing:missing.slice(0,20),materials:d.materials.filter(m=>m.albedo_atlas!=null||m.emissive_atlas!=null).length,
   bakedLighting:!!d.baked_lighting,templateMeshes,unlitTemplates:unlitTemplates.slice(0,20)};
 });
 assert.ok(evidence.atlases.length>0,'Scene has colour atlases');
 for(const a of evidence.atlases){assert.deepEqual(a.loaded,a.exported,'Atlas '+a.index+' decodes at its exported size');assert.equal(a.colorSpace,'srgb');assert.equal(a.channel,2);}
 assert.equal(evidence.withUv,evidence.baked,'Every baked mesh has uv2 for every corner');
 assert.equal(evidence.textured,evidence.baked,'Every baked mesh uses textured materials: '+evidence.missing.join(', '));
 if(evidence.bakedLighting)assert.deepEqual(evidence.unlitTemplates,[],'Swap templates keep live materials under baked lighting');
 await page.evaluate(()=>document.querySelector('aside')&&(document.querySelector('aside').scrollTop=0));
 await page.waitForTimeout(500);
 await page.screenshot({timeout:180000,path:resolve(out,'albedo-orbit.png')});
 const views=[];
 for(const c of cameras){
  await page.setViewportSize({width:c.width||1440,height:c.height||960});
  await page.evaluate(c=>{const q=roomkitQA;q.controls.minDistance=0;q.controls.maxPolarAngle=Math.PI;q.camera.position.fromArray(c.position);q.controls.target.fromArray(c.target);q.camera.fov=c.fov;if(c.up)q.camera.up.fromArray(c.up);q.camera.updateProjectionMatrix();q.camera.lookAt(...c.target);q.controls.update();},c);
  await page.waitForTimeout(800);
  const path=resolve(out,'albedo-view-'+c.name+'.png');await page.locator('canvas').first().screenshot({timeout:180000,path});views.push(path);
 }
 assert.deepEqual(errors,[]);
 await writeFile(resolve(out,'albedo-validation.json'),JSON.stringify({passed:true,...evidence,views,errors,visual_review:'required separately'},null,2));
 console.log('Colour atlas browser validation passed');
}finally{await browser.close();}

import test from 'node:test';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {PassThrough,Writable} from 'node:stream';
import {mkdtempSync,mkdirSync,writeFileSync,rmSync,realpathSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir as osTmpdir} from 'node:os';
import {createNativeControl} from '../server/native-control.mjs';

const tmpdir=()=>realpathSync(osTmpdir());

function makeRepoFixture(){
 const root=mkdtempSync(join(tmpdir(),'strata-stdin-epipe-'));
 const repo=join(root,'repo');
 const directory=join(root,'data');
 const venvBin=process.platform==='win32'?'.venv/Scripts':'.venv/bin';
 const venvPython=process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python';
 for(const p of ['tools','serve',venvBin])mkdirSync(join(repo,p),{recursive:true});
 writeFileSync(join(repo,'setup.py'),'# fixture\n');
 writeFileSync(join(repo,'tools/strata_mcp.py'),'# fixture\n');
 writeFileSync(join(repo,venvPython),'fixture');
 writeFileSync(join(repo,'serve/server.py'),'/v1/responses\n');
 return {root,repo,directory,cleanup:()=>rmSync(root,{recursive:true,force:true})};
}

function defaultRpcResult(message){
 if(message.method==='initialize')return {protocolVersion:'2024-11-05'};
 if(message.method==='tools/list')return {tools:['strata_models','strata_status','strata_install'].map(name=>({name}))};
 if(message.params?.name==='strata_models')return {structuredContent:{families:[],contexts:[32768]}};
 if(message.params?.name==='strata_status')return {structuredContent:{installed:{models:[],data_folder:'/tmp/data'},hardware:{ram_gb:64,gpus:[]},running:[],summary:'ok'}};
 return {structuredContent:{summary:'Ready',plan:{download_gb:1}}};
}

function makeFakeMcpChild({onMessage,stdin}={}){
 const proc=new EventEmitter();
 proc.stdout=new EventEmitter();
 proc.stderr=new EventEmitter();
 proc.exitCode=null;
 proc.killed=false;
 proc.kill=()=>{proc.killed=true;proc.exitCode=0;return true;};
 let lineBuf='';
 const stream=stdin??new Writable({
  write(chunk,_enc,cb){
   lineBuf+=chunk.toString();
   let idx;
   while((idx=lineBuf.indexOf('\n'))>=0){
    const raw=lineBuf.slice(0,idx);
    lineBuf=lineBuf.slice(idx+1);
    if(!raw.trim())continue;
    const msg=JSON.parse(raw);
    if(onMessage){
     const handled=onMessage(msg,proc,cb);
     if(handled===true)return;
    }
    if(msg.id!==undefined){
     const result=defaultRpcResult(msg);
     queueMicrotask(()=>proc.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result})+'\n')));
    }
   }
   cb();
  },
 });
 proc.stdin=stream;
 return proc;
}

test('async EPIPE emitted on child.stdin rejects active RPC without uncaughtException and reconnects cleanly',async()=>{
 const fx=makeRepoFixture();
 const uncaught=[];
 const onUncaught=err=>uncaught.push(err);
 process.on('uncaughtException',onUncaught);
 const spawned=[];
 let planAttempts=0;
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const index=spawned.length;
  const child=makeFakeMcpChild({
   onMessage(msg,proc,cb){
    if(index===0&&msg.method==='tools/call'&&msg.params?.name==='strata_install'){
     planAttempts++;
     cb();
     queueMicrotask(()=>{
      const err=Object.assign(new Error('write EPIPE'),{code:'EPIPE'});
      proc.stdin.emit('error',err);
     });
     return true;
    }
    return false;
   },
  });
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  await control.refresh(true);
  assert.equal(spawned.length,1);

  await assert.rejects(
   control.plan({family:'qwen',model:'IQ2_XS',context:32768}),
   /Native control connection closed|EPIPE/i,
  );
  assert.equal(planAttempts,1);
  assert.equal(spawned[0].killed,true);
  assert.equal(uncaught.length,0,'async EPIPE must not bubble to uncaughtException');

  // Next call should transparently spawn a fresh child and succeed.
  const plan=await control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  assert.equal(plan.summary,'Ready');
  assert.equal(spawned.length,2);
  assert.equal(uncaught.length,0);
 }finally{
  process.off('uncaughtException',onUncaught);
  await control.close();
  fx.cleanup();
 }
});

test('writing to an already-destroyed child.stdin rejects cleanly and allows reconnection',async()=>{
 const fx=makeRepoFixture();
 const uncaught=[];
 const onUncaught=err=>uncaught.push(err);
 process.on('uncaughtException',onUncaught);
 const spawned=[];
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const child=makeFakeMcpChild();
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  await control.refresh(true);
  assert.equal(spawned.length,1);

  // Destroy child.stdin before the next RPC write.
  spawned[0].stdin.destroy();
  assert.equal(spawned[0].stdin.destroyed,true);

  await assert.rejects(
   control.plan({family:'qwen',model:'IQ2_XS',context:32768}),
   /Native control connection closed/,
  );
  assert.equal(spawned[0].killed,true);
  assert.equal(uncaught.length,0);

  // Subsequent call spawns a fresh child and succeeds.
  const plan=await control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  assert.equal(plan.summary,'Ready');
  assert.equal(spawned.length,2);
  assert.equal(uncaught.length,0);
 }finally{
  process.off('uncaughtException',onUncaught);
  await control.close();
  fx.cleanup();
 }
});

test('synchronous throw and async write callback error from stdin.write disconnect and reject',async()=>{
 const fx=makeRepoFixture();
 const spawned=[];
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const index=spawned.length;
  let failOnInstall=index===0?'sync':index===1?'async':null;
  const child=new EventEmitter();
  child.stdout=new EventEmitter();
  child.stderr=new EventEmitter();
  child.killed=false;
  child.kill=()=>{child.killed=true;return true;};
  child.stdin=new EventEmitter();
  child.stdin.destroyed=false;
  child.stdin.writableEnded=false;
  child.stdin.write=(line,cb)=>{
   const msg=JSON.parse(line);
   if(msg.method==='tools/call'&&msg.params?.name==='strata_install'){
    if(failOnInstall==='sync'){
     throw Object.assign(new Error('stream destroyed'),{code:'ERR_STREAM_DESTROYED'});
    }
    if(failOnInstall==='async'){
     queueMicrotask(()=>cb?.(Object.assign(new Error('write EPIPE'),{code:'EPIPE'})));
     return false;
    }
   }
   if(msg.id!==undefined){
    const result=defaultRpcResult(msg);
    queueMicrotask(()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result})+'\n')));
   }
   cb?.(null);
   return true;
  };
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  await control.refresh(true);
  await assert.rejects(control.plan({family:'qwen',model:'IQ2_XS',context:32768}),/stream destroyed/);
  assert.equal(spawned[0].killed,true);

  await assert.rejects(control.plan({family:'qwen',model:'IQ2_XS',context:32768}),/EPIPE/);
  assert.equal(spawned[1].killed,true);

  const plan=await control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  assert.equal(plan.summary,'Ready');
  assert.equal(spawned.length,3);
 }finally{
  await control.close();
  fx.cleanup();
 }
});

test('disconnect or destroyed stdin during initialize await aborts startClient safely and reconnects on next call',async()=>{
 const fx=makeRepoFixture();
 const spawned=[];
 const writesAfterDestroy=[];
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const index=spawned.length;
  const child=new EventEmitter();
  child.stdout=new EventEmitter();
  child.stderr=new EventEmitter();
  child.killed=false;
  child.kill=()=>{child.killed=true;return true;};
  child.stdin=new EventEmitter();
  child.stdin.destroyed=false;
  child.stdin.writableEnded=false;
  child.stdin.write=(line,cb)=>{
   const msg=JSON.parse(line);
   if(child.stdin.destroyed){
    writesAfterDestroy.push(msg);
    throw new Error('should not write after destroy');
   }
   if(index===0&&msg.method==='initialize'){
    // Simulate stdin dying while initialize response is still delivered.
    queueMicrotask(()=>{
     child.stdin.destroyed=true;
     child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result:{protocolVersion:'2024-11-05'}})+'\n'));
    });
    cb?.(null);
    return true;
   }
   if(msg.id!==undefined){
    const result=defaultRpcResult(msg);
    queueMicrotask(()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result})+'\n')));
   }
   cb?.(null);
   return true;
  };
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  await assert.rejects(
   control.plan({family:'qwen',model:'IQ2_XS',context:32768}),
   /Native control connection closed/,
  );
  assert.equal(writesAfterDestroy.length,0,'notifications/initialized must not be written to a destroyed stdin');
  assert.equal(spawned[0].killed,true);

  const refreshed=await control.refresh(true);
  assert.equal(refreshed.available,true);
  const plan=await control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  assert.equal(plan.summary,'Ready');
  assert.equal(spawned.length,2);
 }finally{
  await control.close();
  fx.cleanup();
 }
});

test('explicit disconnect during initialize await rejects without writing notifications/initialized and reconnects cleanly',async()=>{
 const fx=makeRepoFixture();
 const spawned=[];
 const writtenMethods=[];
 let resolveInit=null;
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const index=spawned.length;
  const child=new EventEmitter();
  child.stdout=new EventEmitter();
  child.stderr=new EventEmitter();
  child.killed=false;
  child.kill=()=>{child.killed=true;return true;};
  child.stdin=new EventEmitter();
  child.stdin.destroyed=false;
  child.stdin.writableEnded=false;
  child.stdin.write=(line,cb)=>{
   const msg=JSON.parse(line);
   if(index===0)writtenMethods.push(msg.method);
   if(index===0&&msg.method==='initialize'){
    resolveInit=()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result:{protocolVersion:'2024-11-05'}})+'\n'));
    cb?.(null);
    return true;
   }
   if(msg.id!==undefined){
    const result=defaultRpcResult(msg);
    queueMicrotask(()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result})+'\n')));
   }
   cb?.(null);
   return true;
  };
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  const firstRefresh=control.refresh(true);
  for(let i=0;i<50&&!resolveInit;i++)await new Promise(r=>setTimeout(r,5));
  assert.ok(resolveInit,'initialize should be in flight');

  // Trigger disconnect() while initialize is still pending.
  control.saveModelPort(18556);
  assert.equal(spawned[0].killed,true);
  resolveInit();

  const failedState=await firstRefresh;
  assert.equal(failedState.available,false);
  assert.deepEqual(writtenMethods,['initialize'],'notifications/initialized must not be written after disconnect');

  const okState=await control.refresh(true);
  assert.equal(okState.available,true);
  const plan=await control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  assert.equal(plan.summary,'Ready');
  assert.equal(spawned.length,2);
 }finally{
  await control.close();
  fx.cleanup();
 }
});

test('late EPIPE on a stale client stdin does not disconnect the replacement client',async()=>{
 const fx=makeRepoFixture();
 const uncaught=[];
 const onUncaught=err=>uncaught.push(err);
 process.on('uncaughtException',onUncaught);
 const spawned=[];
 const spawnProcess=(command,args)=>{
  if(!args[0]?.endsWith('strata_mcp.py')){
   const p=new EventEmitter();p.stdout=new EventEmitter();p.stderr=new EventEmitter();p.kill=()=>true;
   queueMicrotask(()=>p.emit('exit',0));
   return p;
  }
  const index=spawned.length;
  let releaseSecondInstall=null;
  const child=makeFakeMcpChild({
   stdin:index===0?new PassThrough():undefined,
   onMessage(msg,proc,cb){
    if(index===1&&msg.method==='tools/call'&&msg.params?.name==='strata_install'){
     cb();
     releaseSecondInstall=()=>proc.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result:{structuredContent:{summary:'SecondClientOk'}}})+'\n'));
     return true;
    }
    return false;
   },
  });
  // For PassThrough on index 0, wire up responder on readable side.
  if(index===0){
   let buf='';
   child.stdin.on('data',chunk=>{
    buf+=chunk.toString();
    let nl;
    while((nl=buf.indexOf('\n'))>=0){
     const line=buf.slice(0,nl);buf=buf.slice(nl+1);
     if(!line.trim())continue;
     const msg=JSON.parse(line);
     if(msg.id!==undefined){
      const result=defaultRpcResult(msg);
      queueMicrotask(()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:msg.id,result})+'\n')));
     }
    }
   });
  }
  child.releaseSecondInstall=()=>releaseSecondInstall?.();
  spawned.push(child);
  return child;
 };
 const control=createNativeControl({directory:fx.directory,defaultRepo:fx.repo,spawnProcess});
 try{
  await control.refresh(true);
  assert.equal(spawned.length,1);

  // Force disconnect of client 0 via saveModelPort, then connect client 1.
  control.saveModelPort(18555);
  assert.equal(spawned[0].killed,true);

  const inFlight=control.plan({family:'qwen',model:'IQ2_XS',context:32768});
  // Wait briefly until client 1 has received the tools/call request.
  for(let i=0;i<50&&spawned.length<2;i++)await new Promise(r=>setTimeout(r,5));
  await new Promise(r=>setTimeout(r,10));
  assert.equal(spawned.length,2);

  // Emit a late EPIPE on the stale client 0 stdin while client 1 has an in-flight RPC.
  spawned[0].stdin.emit('error',Object.assign(new Error('stale EPIPE'),{code:'EPIPE'}));
  assert.equal(spawned[1].killed,false,'stale stdin error must not kill replacement client');
  assert.equal(uncaught.length,0);

  spawned[1].releaseSecondInstall();
  const plan=await inFlight;
  assert.equal(plan.summary,'SecondClientOk');
  assert.equal(uncaught.length,0);
 }finally{
  process.off('uncaughtException',onUncaught);
  await control.close();
  fx.cleanup();
 }
});

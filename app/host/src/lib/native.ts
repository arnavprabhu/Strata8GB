import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';
import type { Hardware, RuntimeModels } from './types';
export interface GpuChoiceOption {key:string;cards:number[];label:string;verdict:'fits'|'tight'|'spills'|'unknown';words:string;notes:string[];recommended:boolean}
export interface GpuChoice {options:GpuChoiceOption[];recommended:string|null;ignored:{name?:string;why_ignored:string}[];cards:number}
export interface NativeSize {/** The first engine that reads this size's files (the catalog), and whether the installed engine is older: the screen then says "needs a newer engine" and offers the update. */engine_min?:string|null;/** A Qwen4 .strata build: does the installed engine folder hold `strata-q4-lite` (its program)? false = "needs a newer engine"; absent/null = not judged. */engine_has_program?:boolean|null;needsNewerEngine?:boolean;id:string;model:string;about:string;download_gb:number;ram_needed_gb:number;experts_gb:number;on_this_pc:string|null;/** The files without the lookup table (the download minus the n-gram / PLE / Engram file): what the fit label and the "Needs" figure use. */fit_gb?:number|null;format?:string;/** The make of card a build runs on (a Hy4-Flash GGUF build: "nvidia"), and its short name in the version list. */gpu_vendor?:string;label?:string;/** Qwen3.6: its own context rule (strata_control/own_path_fit.py via the catalog, #5715). */context_fit?:import('./native-fit').ContextFit|null;/** Tencent Hy4-Flash: where the build's experts go on this PC (strata_control/hy4_fit.py via the catalog). */hy4?:{placement?:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;engram_gb?:number;/** A GGUF build (AngelSlim's, NVIDIA): the RAM it wants against this PC's, in words (strata_control/hy4_gguf.py fit_words). */gguf?:boolean;ram_need_gb?:number;fit?:{level:'ok'|'tight'|'unknown';text:string;suggest:string|null};context?:number}|null;/** Inkling-2-Mini: hardware placement & auto-selection (strata_control/inkling_fit.py via the catalog). */inkling?:{placement:{vram_gb:number;ram_gb:number;ssd_gb:number;full_vram?:boolean};mode:'full_vram'|'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;kv_gb:number;parallel_choices?:number[]}|null;/** inclusionAI Ling-3.2-Air: the memory tier this PC gets (terminal/strata_control/ling32_fit.py via the catalog) and what is different about this make of card (codes in notes; no speed figure). */ling32?:{tier:'A'|'B'|'C'|null;placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;feasible:boolean;backend?:'cuda'|'hip'|'metal'|'sycl';engine_exists?:boolean;mac?:boolean;mac_advice?:string|null;mtp_default?:boolean;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;below?:boolean;advice?:string}[]}|null;/** NemoChonk-Nano-95B-A7B (strata_control/nemochonk_fit.py through the catalog): the same shape as ling32 above. tier A = everything in video memory, B = the hot experts there and the rest in RAM, C = part read from the SSD (mode cross_tier_ssd); it starts on an 8 GB card with the rest in RAM or on the SSD. */nemochonk?:{tier:'A'|'B'|'C'|null;tier_word?:string;placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'cross_tier_ssd';words?:string;recommended:boolean;unified:boolean;context:number;warnings?:unknown[];feasible:boolean;need_more_gb?:number;vision?:boolean;dmtp5?:boolean;kv?:string;elastic?:boolean;resident_pct?:number;backend?:'cuda'|'hip'|'metal'|'sycl';mac?:boolean;no_card?:boolean;cards?:number;/** false: this release ships no engine for this backend on this platform (nemochonk_family.SHIPPED_BACKENDS) */shipped?:boolean;backend_words?:string|null;/** the plain sentences of the Models page: where pictures are read (and its RAM), and why drafting is not there (null when it is) */vision_words?:string;vision_device?:'cpu'|'gpu'|null;vision_ram_gib?:number;drafting_words?:string|null;engine_exists?:boolean}|null;/** The size is not offered on this computer (Control: offered false); offered_note says why. */offered_note?:string|null;/** Qwen4-35B-A3B (strata_control/qwen4_fit.py through the catalog): the build and PLE table this PC gets, where the model lives (mode), the memory it needs, the engine row of this card and whether the engine reads pictures. */qwen4?:{build:'Compact'|'Balanced'|'Ultra'|'UD-Q4_K_XL'|'UD-IQ4_XS'|'UD-IQ3_XXS';/** The model's own context menu (qwen4_fit.CONTEXTS: 8K to 1M). */contexts?:number[];ple:'Q4'|'Q8'|null;recommended_ple?:'Q4'|'Q8';mode:'resident'|'hybrid'|'drive'|'unified'|'short';recommended?:boolean;unified?:boolean;vram_need_gib?:number;ram_need_gib?:number;download_gb?:number;backend?:'cuda'|'hip'|'metal';engine_exists?:boolean;engine_images?:boolean;/** Compact / Balanced: the one plain line for an AMD card when the v3 file no longer fits it but v2 did (qwen4_family.tier_update_hint). */update_hint?:string|null;loop_available?:boolean;/** Parallel requests (.strata builds on NVIDIA / AMD): offered, the menu, the largest, and the measured default for this card and context (qwen4_family.parallel_for). */parallel_ready?:boolean;parallel_choices?:number[];parallel_max?:number;parallel_default?:number;/** The K/V formats this build takes on this card (qwen4_family.kv_choices), the one it starts with, and what Auto does with the draft layer here. */kv?:string;/** true when nobody named a format and the default was stepped down (int8 -> k8v4 -> q4_0) so the context fits; kv_note says so in one line. */kv_stepped?:boolean;kv_note?:string|null;kv_choices?:string[];kv_default?:string;mtp_default?:boolean;mtp_available?:boolean;dflash2_ready?:boolean;/** 0.2.33 (owner: everyone can select DFlash2): Control's one line why DFlash2 cannot be chosen on this PC (qwen4_family.dflash2_reason); null where it can. The menu shows DFlash2 disabled with it, never hidden. */dflash2_note?:string|null;/** where DFlash2 can be chosen but was measured slower than the MTP on this class of card (Pascal): Control's one line (qwen4_family.dflash2_hint) */dflash2_hint?:string|null;/** AMD-ONE 0.2.33: this tier runs on the main strata here (one request; AMD by the gated card classes): the server turns Read pictures on for an AMD tier only then (server/native-vision.mjs). */main_route?:boolean;/** The word table (PLE) choice of this build (the kquants, GSQ-RCO-IQ3_S; empty elsewhere): each table's size and, for the full-precision one, the one line when this PC streams it from the drive. */ple_options?:{id:'default'|'bf16';label:string;kind:string;gb:number;note:string|null;/** what choosing it adds on the card (Control's plan, the same as setup's): RAM where it is held in RAM, the download unless it is on the disk */ram_extra_gb?:number;download_extra_gb?:number}[];ple_hint?:string|null;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;advice?:string}[]}|null;installed:boolean;/** Model files are already present on disk in the models folder even before a run config is created (#7216 / SQv2-20). */files_on_disk?:boolean;/** Path to the discovered local .strata/.gguf weight file on disk when unregistered. */local_files_path?:string;/** Remaining download size in GB when primary model files are already on disk. */remaining_download_gb?:number;/** Inkling-2-Mini: false for a quant 0.2.23 no longer offers (listed only while it is installed; never recommended, never downloaded). */offered?:boolean;/** The line of credit shown with the version (GSQ-RCO: GSQ + RCO by IST Austria DASLab, Apache-2.0). */credit?:string;/** Installed, but the file is an older one than the one offered now (SQ-20 of 0.2.22): the list says so; the old file keeps working and is never deleted. */update_available?:boolean;gpu_options?:GpuChoice|null;images?:boolean;imagesCapable?:boolean;/** A custom build (the person's own .strata or .gguf, used in place): its id is its own run config; `model` is the closest official build. */custom?:boolean;displayName?:string;customBytes?:number;}
export interface NativeFamily {family:string;title:string;about:string;experimental:boolean;images:boolean;sizes:NativeSize[];/** A model of the signed update feed (shown after the built-in ones); `available:false` = this engine does not run it, `unavailable_reason` says so in plain words. */feed?:boolean;available?:boolean;unavailable_reason?:string}
export interface NativeField {id:string;label:string;group:string;type:'number'|'boolean'|'string'|'enum'|'array';min?:number;max?:number;choices?:string[];hint?:string;supported?:boolean}
export interface NativeJob {id:string;kind:string;guided?:boolean;model?:string;family?:string;state:'running'|'done'|'error'|'cancelled';startedAt:string;summary:string;error:string|null;details?:string;result:Record<string,any>|null;progress?:Record<string,any>|null;/** An engine or Strata update beside a loaded model: which step it is on and the models it concerns (the app words these itself). */step?:'downloading'|'applying'|'getting-ready'|'stopping'|'stopped';models?:string[]}
export interface NativeInstance {id:string;/** #7918: the model loaded without its draft layer or drafter; the page offers the download (kind, size in GB). */drafterOffer?:{kind:"mtp"|"dflash2";gb:number|null};/** the same while the file is missing, whatever the person answered to the offer: the Drafting choice names the download */drafterMissing?:{kind:"mtp"|"dflash2";gb:number|null};drafterReady?:boolean;/** which drafter the Download on this loaded model fetched (0.2.33): DFlash2 offers "Reload to use DFlash2", since the running engine keeps its drafter until the next load */drafterReadyKind?:"mtp"|"dflash2";/** a Qwen4 model whose engine cannot read pictures yet (false): the load works, attaching a picture says it comes later */visionReady?:boolean;apiModelId:string;model:string;label:string;/** A custom build (the person's own model files, used in place). */custom?:boolean;arch?:string|null;aliases?:string[];vision?:boolean;resourceProfile?:'work'|'performance'|null;context?:number;port:number;gpus:number[];status:'loading'|'ready'|'unloading'|'error';phase:string;loadedAt:string;error:string|null;/** One short line when the model was loaded without picture reading although it was on (no internet for the picture files, no room on the disk). */picturesNote?:string;metrics:Record<string,any>|null}
export interface NativeInstanceTelemetryDelta {
  id: string;
  status: NativeInstance['status'];
  phase: string;
  error: string | null;
  metrics: {
    time?: number;
    live?: Record<string, any>;
    hardware?: Record<string, any>;
    totals?: Record<string, any>;
    engine?: Record<string, any>;
    latestSample?: Record<string, any>;
    requestsVersion?: string;
    newRequests?: Record<string, any>[];
    mcp?: Record<string, any>;
  } | null;
}
export interface NativeMetricsDelta {
  rev?: number;
  defaultId?: string | null;
  instances: NativeInstanceTelemetryDelta[];
}
export interface NativeState {
  /** Monotonic host revision counter for cheap change detection. */
  rev?: number;
  /** The host has not had an answer from Control yet (it is still starting): not "nothing installed". */
  checking?: boolean;
  /** The picture reader (strata-vision) is installed with the engine, so models marked for pictures can read them here. */
  /** Strata Control's view of the engine for this computer (the app): usable false = none found or recognised; `notice` says why in plain words. */
  engine?:{usable:boolean;notice?:string|null;wrongMake?:boolean;version?:string|null;/** Installed shape engines (e.g. strata-inkling, strata-hy4) reported by Control. */shapes?:{shape:string;component:string;usable:boolean;version?:string|null;backend?:string|null;notice?:string|null}[];/** What the last update check found newer (kept on this PC, read without the network): the engine, the app. */updateAvailable?:{engine?:string|null;app?:string|null}|null};
  visionReader?: boolean;/** The installed app (Strata Control is bundled): picture files, engines and updates go through it. */packaged?: boolean;available:boolean;repo:string;downloadDirectory?:string;/** Free bytes on the drive that holds the models folder. */downloadFreeBytes?:number|null;downloadTotalBytes?:number|null;version?:string|null;summary:string;error:string|null;catalog:{families:NativeFamily[];contexts:number[];recommendation:{family:string|null;model:string|null;context?:number;why?:string};context_note:string}|null;installed:{models:{model:string;config:string;model_name:string;ready:boolean;/** Qwen4-35B-A3B Compact / Balanced that is still the v2 file: the v3 file is offered (Control: strata_control/qwen4_update.py). v2 is a whole, runnable install. */update?:{from:string;to:string;oldBytes:number;newBytes:number;converted:boolean;engineBytes?:number;engine?:{from:string|null;to:string|null}|null};/** Qwen4 .strata model on strata-q4-lite that the route rule now sends to the main engine (Control: strata_control/qwen4_move.py): the first Load runs the one-time move. ok = the disk and the picture reader allow it now; note = why not, in one plain sentence. */move?:{build:string;minutes:number;pictures?:boolean;need_gb?:number;free_gb?:number|null;ok:boolean;reason?:string|null;note?:string|null;converted?:boolean}|null;/** A custom build kept in place (Control writes its own run config, with these fields): only the run config is removed, never the person's files. */custom?:boolean;display_name?:string;base_family?:string;base_model?:string;custom_bytes?:number;/** A DeepSeek model of an earlier Strata (Control's models list: no longer run): its one line and Control's refusal. */retired?:{line:string;refusal:string};/** The picture-reading files are on this computer (notes-split-agent8.md, item 8). */visionPrepared?:boolean;/** The picture choice saved was made with a reader present (ui_vision_chosen): an off holds even without the picture files. */visionChosen?:boolean;/** The data folder the model's own run config keeps its pack and draft layer in (not the app's models folder). */runDataFolder?:string;context?:number;kv?:string;images?:string;visionEnabled?:boolean;visionDevice?:string;lowRamMode?:string;/** Control: the saved options were planned by an older Strata; refresh = preparing again re-plans them and keeps what the person set (strata_control/state_epoch.py). */settings_epoch?:{stale:boolean;refresh:boolean;why:string|null};/** The Main / Helper / Off per card the model was last started with (its run config's gpu_roles), when it has them. */gpuRoles?:Record<string,string>;resourceProfile?:'work'|'performance';/** The Drafting choice saved with the model: auto | mtp | dflash2 | off. */drafting?:string;/** The draft layer (MTP) is on for this model: Ling-3.2-Air has its sidecar file named in the run config and it was not switched off; the other models say true unless switched off. */draftLayer?:boolean;/** Ling-3.2-Air's Draft layer (MTP) choice as saved: auto (the engine decides at start), on (forced) or off. */lingMtp?:'auto'|'on'|'off'|'dflash2';/** Qwen4-35B-A3B's Loop (2 steps) as saved: off (the default) or on (the run config names the Loop file). */q4Loop?:'off'|'on';/** Qwen4-35B-A3B's word table (PLE) as saved (run config qwen4_ple): default (the build's own) or bf16 (full precision); a kquants build and GSQ-RCO-IQ3_S only. */q4Ple?:'default'|'bf16';/** Ling-3.2-Air's Expert skip as saved: off (the default), medium (--skip-tau 0.05) or custom (another value written by hand). */lingSkip?:'off'|'medium'|'custom';/** The context was picked by a person (a marker saved with the model); a saved 32K without it is the old default. */contextChosen?:boolean;dataFolder?:string;diskGb?:number;diskBytes?:number;/** Files this model shares with another (the picture reader, the draft layer): counted once, in `usage`. */sharedBytes?:number;/** What Delete frees: files in Strata's own folders that no other model uses. */removableGb?:number;missing_files?:string[]}[];/** What all models take on disk, from their real files, shared files counted once. */usage?:{total_bytes:number;total_gb:number;shared_bytes:number;shared_gb:number;models:Record<string,{bytes:number;gb:number}>}|null;data_folder:string;engine:{version:string|null}}|null;hardware:{ram_gb:number;engine_vendor?:string;gpus:{index:number;name:string;vram_gb:number;usable:boolean;/** SMs x clock: only the order between cards matters (strata_control/gpu_roles.py). */speed?:number;vendor?:string;uma?:boolean;/** a unified-memory chip's BIOS carve-out (setup.py amd_apply_uma) */dedicated_gb?:number;integrated?:boolean;unified_gb?:number;problem?:string|null}[]}|null;fields:NativeField[];instances:NativeInstance[];defaultId:string|null;/** Models an engine update stopped, to offer starting them again with the same settings (updated: false = the update did not finish, the old engine is unchanged). */stoppedForUpdate?:{updated:boolean;at:string;models:{id:string;label:string}[]}|null;jobs:NativeJob[];capabilities:{/** The engine serves DFlash2 (Control says): the Drafting choice then offers it. */dflash2?:boolean;/** Control's word that DFlash2 uses the converted pack (the selector as Q4_0 rows, 175 MiB less graphics memory): the fit says 0.72 GB instead of 0.89 */dflash2Selq4?:boolean;/** Control's plan: the all-cards split engine takes an Auto start on this computer (it runs the MTP, so Auto is the MTP, not DFlash2) */dflash2Split?:boolean;/** What was measured on this kind of card, in Control's words (null until Control answers). */dflash2Support?:{level:'tested'|'slower'|'untested';line:string}|null;responses?:boolean;updates:boolean;rollback:boolean;calibration:boolean;componentUpdates?:boolean}}
const MAX_HISTORY_SAMPLES=60,MAX_METRICS_REQUESTS=200;
let state:NativeState|null=null;
let structuralState:NativeState|null=null;
let phaseStructuralState:NativeState|null=null;
const listeners=new Set<()=>void>();
/** True once the first read of the native state has ended, whatever its answer: until then the Models page must not pick a model of its own (#3740). */
let settled=false;
export const nativeSettled=()=>settled;
export function subscribeNative(fn:()=>void){listeners.add(fn);return()=>{listeners.delete(fn);};}
function sameShallowObj(a:Record<string,any>|null|undefined,b:Record<string,any>|null|undefined):boolean{
 if(a===b)return true;
 if(!a||!b||typeof a!=='object'||typeof b!=='object')return false;
 const ka=Object.keys(a),kb=Object.keys(b);
 if(ka.length!==kb.length)return false;
 for(const k of ka)if(!Object.is(a[k],b[k]))return false;
 return true;
}
function sameArrayPrimitives(a:readonly unknown[]|undefined,b:readonly unknown[]|undefined):boolean{
 if(a===b)return true;
 if(!a||!b||a.length!==b.length)return false;
 for(let i=0;i<a.length;i++)if(!Object.is(a[i],b[i]))return false;
 return true;
}
function sameMcpMeta(a:Record<string,any>|null|undefined,b:Record<string,any>|null|undefined):boolean{
 if(a===b)return true;
 if(!a||!b)return false;
 const sa=Array.isArray(a.servers)?a.servers:[],sb=Array.isArray(b.servers)?b.servers:[];
 if(a.tools!==b.tools||sa.length!==sb.length)return false;
 for(let i=0;i<sa.length;i++)if(sa[i]?.name!==sb[i]?.name||sa[i]?.status!==sb[i]?.status||sa[i]?.state!==sb[i]?.state||sa[i]?.error!==sb[i]?.error)return false;
 return true;
}
function sameInstanceStructural(a:NativeInstance,b:NativeInstance,includePhase:boolean):boolean{
 if(a===b)return true;
 if(a.id!==b.id||a.apiModelId!==b.apiModelId||a.model!==b.model||a.label!==b.label||a.custom!==b.custom||a.arch!==b.arch||a.vision!==b.vision||a.visionReady!==b.visionReady||a.resourceProfile!==b.resourceProfile||a.context!==b.context||a.port!==b.port||a.status!==b.status||a.loadedAt!==b.loadedAt||a.error!==b.error||a.picturesNote!==b.picturesNote||a.drafterReady!==b.drafterReady||a.drafterReadyKind!==b.drafterReadyKind)return false;
 if(includePhase&&a.phase!==b.phase)return false;
 if(!sameArrayPrimitives(a.gpus,b.gpus)||!sameArrayPrimitives(a.aliases,b.aliases))return false;
 if(!sameShallowObj(a.drafterOffer,b.drafterOffer)||!sameShallowObj(a.drafterMissing,b.drafterMissing))return false;
 if(!sameShallowObj(a.metrics?.engine,b.metrics?.engine)||!sameMcpMeta(a.metrics?.mcp,b.metrics?.mcp))return false;
 return true;
}
function sameStructuralState(a:NativeState|null,b:NativeState,includePhase:boolean):boolean{
 if(a===b)return true;
 if(!a)return false;
 if(a.available!==b.available||a.checking!==b.checking||a.visionReader!==b.visionReader||a.packaged!==b.packaged||a.repo!==b.repo||a.downloadDirectory!==b.downloadDirectory||a.downloadFreeBytes!==b.downloadFreeBytes||a.downloadTotalBytes!==b.downloadTotalBytes||a.version!==b.version||a.summary!==b.summary||a.error!==b.error||a.defaultId!==b.defaultId)return false;
 if(a.catalog!==b.catalog||a.installed!==b.installed||a.hardware!==b.hardware||a.fields!==b.fields||a.jobs!==b.jobs||a.capabilities!==b.capabilities||a.engine!==b.engine||a.stoppedForUpdate!==b.stoppedForUpdate)return false;
 if(a.instances.length!==b.instances.length)return false;
 for(let i=0;i<a.instances.length;i++)if(!sameInstanceStructural(a.instances[i],b.instances[i],includePhase))return false;
 return true;
}
function sameNativeState(a:NativeState,b:NativeState):boolean{
 if(a===b)return true;
 if(a.rev!==b.rev)return false;
 if(!sameStructuralState(a,b,true))return false;
 for(let i=0;i<a.instances.length;i++){
  const am=a.instances[i].metrics,bm=b.instances[i].metrics;
  if(am===bm)continue;
  if(!am||!bm)return false;
  if(am.time!==bm.time||am.requestsVersion!==bm.requestsVersion)return false;
  if(!sameShallowObj(am.live,bm.live)||!sameShallowObj(am.hardware,bm.hardware)||!sameShallowObj(am.totals,bm.totals))return false;
  const ar=Array.isArray(am.requests)?am.requests.length:0,br=Array.isArray(bm.requests)?bm.requests.length:0;
  if(ar!==br)return false;
 }
 return true;
}
export function instanceRequestsVersion(metrics:Record<string,any>|null|undefined):string{
 if(!metrics)return '0';
 const total=Number(metrics.totals?.requests)||0;
 const reqs=Array.isArray(metrics.requests)?metrics.requests:[];
 const head=reqs[0];
 return `${total}:${head?.id??''}:${head?.time??''}:${reqs.length}`;
}
function commitState(next:NativeState){
 state=next;
 if(!sameStructuralState(structuralState,next,false))structuralState=next;
 if(!sameStructuralState(phaseStructuralState,next,true))phaseStructuralState=next;
 listeners.forEach(fn=>fn());
}
/* A full read (the HTTP poll or a structural 'native' event) is a fresh JSON object every time: keep the previous object for every slice
   that did not change, so the structural selectors stay reference-stable and an unchanged read wakes no listener (as the old whole-state compare did). */
const sameJson=(a:unknown,b:unknown)=>a===b||JSON.stringify(a)===JSON.stringify(b);
function reuseUnchanged(prev:NativeState,next:NativeState):NativeState{
 const out:Record<string,unknown>={...next};
 const before=prev as unknown as Record<string,unknown>;
 for(const k of Object.keys(out)){
  if(k==='instances')continue;
  if(k in before&&sameJson(before[k],out[k]))out[k]=before[k];
 }
 const prevById=new Map(prev.instances.map(i=>[i.id,i]));
 const instances=next.instances.map(i=>{const p=prevById.get(i.id);return p&&sameJson(p,i)?p:i;});
 out.instances=instances.length===prev.instances.length&&instances.every((i,n)=>i===prev.instances[n])?prev.instances:instances;
 return out as unknown as NativeState;
}
function put(value:NativeState){
 if(state){
  if(typeof value.rev==='number'&&typeof state.rev==='number'&&value.rev<state.rev)return;
  if(sameNativeState(state,value))return;
  value=reuseUnchanged(state,value);
  const a=state as unknown as Record<string,unknown>,b=value as unknown as Record<string,unknown>;
  const ka=Object.keys(a),kb=Object.keys(b);
  if(ka.length===kb.length&&kb.every(k=>Object.is(a[k],b[k])))return;
 }
 commitState(value);
}
export function mergeNativeTelemetry(prev:NativeState|null,delta:NativeMetricsDelta):{next:NativeState|null;needsHydration:boolean}{
 if(!prev)return {next:null,needsHydration:true};
 if(typeof delta.rev==='number'&&typeof prev.rev==='number'&&delta.rev<=prev.rev)return {next:prev,needsHydration:false};
 const byId=new Map<string,NativeInstanceTelemetryDelta>();
 for(const item of delta.instances)if(item&&typeof item.id==='string')byId.set(item.id,item);
 let needsHydration=false;
 for(const id of byId.keys())if(!prev.instances.some(i=>i.id===id))needsHydration=true;
 let changed=delta.defaultId!==undefined&&delta.defaultId!==prev.defaultId;
 const nextInstances=prev.instances.map(inst=>{
  const d=byId.get(inst.id);
  if(!d)return inst;
  changed=true;
  let mergedMetrics:Record<string,any>|null=null;
  if(d.metrics!==null){
   const prevM=inst.metrics??{};
   const prevHistory=prevM.history&&typeof prevM.history==='object'?prevM.history as Record<string,unknown[]>:null;
   let nextHistory:Record<string,unknown[]>|undefined=prevHistory??undefined;
   if(d.metrics.latestSample&&typeof d.metrics.latestSample==='object'){
    const duplicateTime=typeof d.metrics.time==='number'&&typeof prevM.time==='number'&&d.metrics.time<=prevM.time;
    if(!duplicateTime){
     const base=prevHistory?{...prevHistory}:{};
     for(const [k,v] of Object.entries(d.metrics.latestSample)){
      const arr=Array.isArray(base[k])?base[k]:[];
      base[k]=arr.length>=MAX_HISTORY_SAMPLES?[...arr.slice(arr.length-MAX_HISTORY_SAMPLES+1),v]:[...arr,v];
     }
     nextHistory=base;
    }
   }
   let nextReqs:Record<string,any>[]=Array.isArray(prevM.requests)?prevM.requests:[];
   if(Array.isArray(d.metrics.newRequests)&&d.metrics.newRequests.length){
    const seen=new Set<string>();
    const combined:Record<string,any>[]=[];
    for(const r of [...d.metrics.newRequests,...nextReqs]){
     const key=`${r?.id??''}:${r?.time??''}`;
     if(seen.has(key))continue;
     seen.add(key);
     combined.push(r);
    }
    combined.sort((a,b)=>(Number(b?.time)||0)-(Number(a?.time)||0));
    nextReqs=combined.slice(0,MAX_METRICS_REQUESTS);
   }
   const nextTotals=d.metrics.totals!==undefined?d.metrics.totals:prevM.totals;
   const localRv=instanceRequestsVersion({totals:nextTotals,requests:nextReqs});
   if(typeof d.metrics.requestsVersion==='string'&&d.metrics.requestsVersion!==localRv)needsHydration=true;
   const nextEngine=d.metrics.engine!==undefined?(sameShallowObj(prevM.engine,d.metrics.engine)?prevM.engine:d.metrics.engine):prevM.engine;
   const nextMcp=d.metrics.mcp!==undefined?(sameMcpMeta(prevM.mcp,d.metrics.mcp)?prevM.mcp:d.metrics.mcp):prevM.mcp;
   mergedMetrics={
    ...prevM,
    ...(d.metrics.time!==undefined?{time:d.metrics.time}:{}),
    ...(d.metrics.live!==undefined?{live:d.metrics.live}:{}),
    ...(d.metrics.hardware!==undefined?{hardware:d.metrics.hardware}:{}),
    ...(nextTotals!==undefined?{totals:nextTotals}:{}),
    ...(nextEngine!==undefined?{engine:nextEngine}:{}),
    ...(nextHistory!==undefined?{history:nextHistory}:{}),
    requests:nextReqs,
    requestsVersion:d.metrics.requestsVersion??localRv,
    ...(nextMcp!==undefined?{mcp:nextMcp}:{}),
   };
  }
  return {...inst,status:d.status,phase:d.phase,error:d.error,metrics:mergedMetrics};
 });
 if(!changed)return {next:prev,needsHydration};
 const next:NativeState={
  ...prev,
  ...(typeof delta.rev==='number'?{rev:delta.rev}:{}),
  ...(delta.defaultId!==undefined?{defaultId:delta.defaultId}:{}),
  instances:nextInstances,
 };
 return {next,needsHydration};
}
/** The host pushes its whole native state (jobs included) at every structural step: the page shows it at once, without waiting for the next poll. */
export function applyNativeEvent(value:unknown){if(value&&typeof value==='object'&&'available' in value&&'jobs' in value)put(value as NativeState);}
/** The host pushes compact live telemetry deltas on 2-second polls: merge in place without replacing unchanged static slices. */
export function applyNativeMetricsEvent(value:unknown){
 if(!value||typeof value!=='object'||!Array.isArray((value as NativeMetricsDelta).instances))return;
 const {next,needsHydration}=mergeNativeTelemetry(state,value as NativeMetricsDelta);
 if(next&&next!==state)commitState(next);
 if(needsHydration)void refreshNative();
}
const READ_LIMIT_MS=60000;
function read(force:boolean):Promise<void>{
 const request=api.get<NativeState>(`/api/native${force?'?refresh=1':''}`);
 // A read that never answers must not freeze the page: after the limit the next poll starts a fresh one.
 let stop:ReturnType<typeof setTimeout>|undefined;
 const limit=new Promise<never>((_,reject)=>{stop=setTimeout(()=>reject(new Error('The host did not answer in time.')),READ_LIMIT_MS);});
 return Promise.race([request,limit]).then(put).catch(error=>{if(state){commitState({...state,error:error.message,instances:state.instances.map(i=>({...i,metrics:null,phase:'unavailable'}))});}}).finally(()=>{clearTimeout(stop);if(!settled){settled=true;listeners.forEach(fn=>fn());}});
}
/* Two kinds of read that never wait for each other: the light poll (the host answers at once with the jobs it holds) and the forced read after an action (the host
   re-reads the installation, which can take many seconds while a download is writing). A slow forced read used to hold every later poll, so a running download looked stuck. */
let light:Promise<void>|null=null,forced:Promise<void>|null=null,again=false;
/** A forced refresh (after an action) never joins a read that began before the action: that read cannot know about the new job. It waits for it, then reads again. */
export function refreshNative(force=false):Promise<void>{
 if(!force){if(light)return light;light=read(false).finally(()=>{light=null;});return light;}
 if(forced){if(again)return forced;again=true;return forced.then(()=>{again=false;return refreshNative(true);});}
 forced=read(true).finally(()=>{forced=null;});return forced;
}
const POLL_MS=2500,RUNNING_POLL_MS=1000;
let users=0,timeout:ReturnType<typeof setTimeout>|null=null,watching=false,sseConnected=false;
const hidden=()=>typeof document!=='undefined'&&document.visibilityState==='hidden';
/** How long until the next poll: quicker while a download or load is running, none while the window is hidden. The poll keeps running while the
    event stream is live: the host re-reads Control (models started by the Terminal, an install it is running, the first read that failed) only when
    the page asks, and a structural 'native' frame a busy stream skipped is not sent again. An unchanged answer wakes no listener (put). */
export const nativePollDelay=(value:NativeState|null,isHidden=false,_isSseConnected=false):number|null=>isHidden?null:value?.jobs?.some(j=>j.state==='running')?RUNNING_POLL_MS:POLL_MS;
export function setNativeSseConnected(connected:boolean){
 const was=sseConnected;
 sseConnected=connected;
 schedule();
 if(connected&&!was&&users&&!hidden())void refreshNative();
}
function schedule(){
 if(timeout){clearTimeout(timeout);timeout=null;}
 if(!users)return;
 const wait=nativePollDelay(state,hidden(),sseConnected);
 if(wait===null)return;
 timeout=setTimeout(()=>{timeout=null;void refreshNative().finally(schedule);},wait);
}
const shown=()=>{if(!hidden()&&users){void refreshNative();schedule();}};
const onVisibility=()=>{if(hidden()){if(timeout){clearTimeout(timeout);timeout=null;}}else shown();};
const identityNative=<T,>(s:NativeState|null):T=>s as unknown as T;
/** Reference-stable projection of NativeState that ignores 2-second live telemetry and phase ticks. */
export const selectNativeStructural=(s:NativeState|null):NativeState|null=>s===state?structuralState:s;
/** Reference-stable projection of NativeState that ignores numeric telemetry ticks while still updating on phase changes. */
export const selectNativePhaseStructural=(s:NativeState|null):NativeState|null=>s===state?phaseStructuralState:s;
export function useNative<T=NativeState|null>(selector:(s:NativeState|null)=>T=identityNative):T{
 const slice=useSyncExternalStore(subscribeNative,()=>selector(state),()=>selector(state));
 const running=useSyncExternalStore(subscribeNative,()=>state?.jobs?.some(j=>j.state==='running')??false,()=>false);
 useEffect(()=>{
  users++;if(!hidden())void refreshNative().finally(schedule);
  if(!watching&&typeof document!=='undefined'){watching=true;document.addEventListener('visibilitychange',onVisibility);window.addEventListener('focus',shown);}
  return()=>{users--;if(!users){if(timeout){clearTimeout(timeout);timeout=null;}if(watching&&typeof document!=='undefined'){watching=false;document.removeEventListener('visibilitychange',onVisibility);window.removeEventListener('focus',shown);}}};
 },[]);
 // a new job (or its end) changes how fast the next poll should come
 useEffect(()=>{schedule();},[running]);
 return slice;
}
export const nativeState=()=>state;
/** QAGUI 0213: the engine answered but Control's list of installed models has not arrived yet (the first seconds after a start): a downloaded model must not be offered as a download. */
export const installedListPending=(value:Pick<NativeState,'available'|'installed'|'error'|'checking'>|null|undefined):boolean=>!!value&&(value.checking===true||value.available===true&&!value.installed&&!value.error);
/** FIX-APP A2: the first-run "Your model" step has no version list yet because the host is still reading the PC (nothing read yet, Control still starting, or the engine
 *  answered and its catalog has not come): the page says it is checking, not "Connect engine" with a disabled Continue. A real "no installation" answer (`available` false
 *  after the reads, or an error) is not loading. */
export const catalogLoading=(value:Pick<NativeState,'available'|'catalog'|'error'|'checking'>|null|undefined):boolean=>!value||value.checking===true||(value.available===true&&!value.catalog&&!value.error);
/** Connection-list projection only; memory reservations are not inferred. */
export function nativeRouting(native:NativeState|null,hardware:Hardware|null):RuntimeModels|null{
 if(!native?.instances.length)return null;
 return {revision:Date.now(),mode:'real',capabilities:{multipleModels:true,deviceAssignment:true},defaultId:native.defaultId,instances:native.instances.filter(i=>i.status==='ready').map(i=>({id:i.id,apiModelId:i.apiModelId,variantId:i.model,family:i.label,name:i.model,quant:i.model,loadedAt:i.loadedAt,status:'ready',phase:i.phase as RuntimeModels['instances'][number]['phase'],active:i.metrics?.live?.running??0,queued:i.metrics?.live?.queued??0,prompt:{done:0,total:0,pct:0},outputTps:i.metrics?.live?.tok_s??0,promptTps:i.metrics?.live?.prefill_tok_s_mean??0,context:{usedTokens:0,maxTokens:i.metrics?.engine?.max_context??i.context??0,pct:0},gpuIds:/* Automatic placement names no card in the config: the cards the engine reports (or the only card) are the ones it runs on. */(i.gpus.length?i.gpus:(i.metrics?.hardware?.gpus??[]).map((g:{index:number})=>g.index).filter((n:unknown)=>typeof n==='number')).map((index:number)=>{const g=hardware?.gpus.find(g=>g.index===index);return g?.id??`${g?.vendor??'native'}:${index}`;}),memory:{context:i.metrics?.engine?.max_context??i.context??0,ramGb:0,gpuGb:0,spillGb:0,reserveGb:0,totalGb:0,devices:[]}})),memory:{ramGb:0,budgetGb:0,reserveGb:0,totalGb:0,fits:true,devices:[]}};
}
export async function nativeAction<T=unknown>(path:string,body:unknown={}){const result=await api.post<T>(`/api/native/${path}`,body);
 // A started operation is a job: show it at once instead of waiting for the next read (the owner saw download progress only after switching tabs).
 const job=result as unknown as NativeJob|undefined;
 if(state&&job&&typeof job.id==='string'&&path==='operations'&&!state.jobs.some(j=>j.id===job.id))commitState({...state,jobs:[...state.jobs,job]});
 await refreshNative(true);return result;}

export {nativeVersionLabel} from './native-catalog';

"use strict";
const $ = (id) => document.getElementById(id);
const state = {project:null, scan:null, loading:false, job:null, cineMode:false, cineLoad:null, cineVolume:null, cinePlane:"axial", slices:{axial:0,coronal:0,sagittal:0}, images:{}, sequences:{}, timers:{}};
const planes = {axial:2,coronal:1,sagittal:0};
const cinePlayback = createCinePlayback(renderCineFrame, updateCineControls, (error)=>toast("Playback paused. "+error.message));
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = (value, places=2) => value == null ? "—" : Number(value).toLocaleString(undefined,{minimumFractionDigits:places,maximumFractionDigits:places});
const pct = (value) => value == null ? "—" : num(value*100)+"%";
const icon = (name) => '<svg aria-hidden="true"><use href="#i-'+name+'"/></svg>';

async function api(path, options={}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(()=>({detail:"Unexpected server response"}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}
function toast(message) {
  $("toast").textContent=message; $("toast").hidden=false;
  clearTimeout(state.timers.toast);
  state.timers.toast=setTimeout(()=>$("toast").hidden=true,6500);
}
function error(message) {
  $("global-error").textContent=message; $("global-error").hidden=false;
}
function controls() {
  if (state.loading) {
    cinePlayback.pause();
    cancelCineLoad();
  }
  updateCineControls();
  $("load-example").disabled=state.loading;
  $("run-model").disabled=state.loading || !!state.job || !state.scan || !state.project?.model;
  $("focus-tumor").disabled=!state.scan?.lesions.length;
  const reference=$("overlay-source").querySelector('option[value="reference"]');
  reference.disabled=!state.scan?.has_reference;
  if (reference.disabled && $("overlay-source").value==="reference") $("overlay-source").value="prediction";
}
function updateCineControls() {
  $("play-cine").disabled=state.loading || !!state.cineLoad || !state.scan;
  $("play-cine").textContent=cinePlayback.playing?"Pause cine":"Play cine";
  $("cine-status").textContent=state.cineLoad?"Buffering scan…":cinePlayback.playing?"Playing":"Paused";
  $("cine-status").hidden=!state.cineMode && !state.cineLoad;
  $("show-slice-sliders").hidden=!state.cineMode;
}
function setCineMode(active) {
  state.cineMode=active;
  for (const plane of Object.keys(planes)) {
    $("slice-"+plane).hidden=active;
    $("cine-frame-"+plane).hidden=!active;
    if (active) $("image-"+plane).hidden=true;
  }
  updateCineControls();
}
function cancelCineLoad() {
  state.cineLoad?.abort();
  state.cineLoad=null;
}
function resetCinePosition(plane="axial") {
  state.cinePlane=plane;
  if (!state.cineVolume) return;
  const axis=planes[plane], shape=state.cineVolume.shape;
  const count=cineFrameCount(shape);
  const current=state.cineVolume.previewIndex(axis,state.slices[plane]);
  cinePlayback.reset(count,cineSliceIndex(current,shape[axis],count));
}
async function toggleCine() {
  if (cinePlayback.playing) {
    cinePlayback.pause();
    return;
  }
  if (state.loading || state.cineLoad || !state.scan) return;
  if (!state.cineVolume) {
    const request=new AbortController();
    const canvases=[];
    for (const [plane,axis] of Object.entries(planes)) canvases[axis]=$("cine-frame-"+plane);
    state.cineLoad=request;
    updateCineControls();
    try {
      const volume=await loadCineVolume(state.scan,canvases,request.signal);
      if (request.signal.aborted) return;
      state.cineVolume=volume;
    } catch (error) {
      if (!request.signal.aborted) toast("Could not start cine: "+error.message);
      return;
    } finally {
      if (state.cineLoad===request) {
        state.cineLoad=null;
        updateCineControls();
      }
    }
  }
  if (!state.cineMode) {
    resetCinePosition(state.cinePlane);
    invalidateViews();
    setCineMode(true);
    renderCineFrame(cinePlayback.position);
  }
  cinePlayback.play();
}
function activateTab() {
  const ids=["overview","workspace","measurements","evaluation","downloads","guide"];
  const requested=location.hash.replace("#","");
  const selected=ids.includes(requested)?requested:"overview";
  if (selected!=="workspace") {
    cinePlayback.pause();
    cancelCineLoad();
    updateCineControls();
  }
  document.querySelectorAll(".navigation [role=tab]").forEach(tab=>{
    const active=tab.id==="tab-"+selected;
    tab.setAttribute("aria-selected",String(active));
    tab.tabIndex=active?0:-1;
  });
  ids.forEach(id=>$("panel-"+id).hidden=id!==selected);
  $("page-label").textContent=$("tab-"+selected).textContent.trim();
  if (selected==="workspace" && state.scan) refreshViews();
  if (selected==="overview" && state.scan) renderHero();
}
function createViewers() {
  $("viewer-grid").innerHTML=Object.keys(planes).map(plane=>
    '<article class="plane"><div class="plane-head"><strong>'+plane[0].toUpperCase()+plane.slice(1)+
    '</strong><span class="plane-code">'+({axial:"TRANSVERSE",coronal:"FRONTAL",sagittal:"LATERAL"}[plane])+
    '</span></div><div class="plane-image"><img id="image-'+plane+'" alt="'+plane+' CT plane" hidden>'+
    '<canvas id="cine-frame-'+plane+'" role="img" aria-label="'+plane+' cine view" hidden></canvas></div>'+
    '<div class="plane-controls"><label for="slice-'+plane+'">'+
    (plane==="sagittal"?"P to A / I to S":plane==="coronal"?"L to R / I to S":"L to R / P to A")+
    '<output id="slice-output-'+plane+'">—</output><input id="slice-'+plane+'" type="range" min="0" max="1" value="0" disabled aria-label="'+
    plane+' slice"></label></div></article>').join("");
  Object.keys(planes).forEach(plane=>$("slice-"+plane).addEventListener("input",()=>{
    state.slices[plane]=Number($("slice-"+plane).value);
    resetCinePosition(plane);
    updateSliceLabel(plane); scheduleView(plane);
  }));
}
function updateSliceLabel(plane) {
  $("slice-output-"+plane).textContent=state.scan ? (state.slices[plane]+1)+" / "+state.scan.shape[planes[plane]] : "—";
}
function sliceUrl(plane,index,source=$("overlay-source").value) {
  return "/api/cases/"+state.scan.id+"/slice/"+plane+"/"+index+"?source="+source+
    "&level="+$("level").value+"&width="+$("window").value+"&opacity="+Number($("opacity").value)/100;
}
async function requestSlice(plane,index) {
  const response=await fetch(sliceUrl(plane,index));
  if (!response.ok) { const data=await response.json(); throw new Error(data.detail); }
  return response.blob();
}
function showPlane(plane,blob) {
  if (state.images[plane]) URL.revokeObjectURL(state.images[plane]);
  state.images[plane]=URL.createObjectURL(blob);
  $("image-"+plane).src=state.images[plane]; $("image-"+plane).hidden=false;
}
async function renderPlane(plane) {
  if (!state.scan) return;
  const seq=(state.sequences[plane]||0)+1; state.sequences[plane]=seq;
  try {
    const blob=await requestSlice(plane,state.slices[plane]);
    if (state.sequences[plane]!==seq) return;
    showPlane(plane,blob);
  } catch (e) { if(state.sequences[plane]===seq) toast("Could not load "+plane+" image: "+e.message); }
}
function renderCineFrame(position) {
  const volume=state.cineVolume;
  const shape=volume.shape;
  const count=cineFrameCount(shape);
  const slices=shape.map(size=>cineSliceIndex(position,count,size));
  volume.draw(slices,{
    source:$("overlay-source").value, level:Number($("level").value),
    width:Number($("window").value), opacity:Number($("opacity").value)/100,
  });
  for (const [plane,axis] of Object.entries(planes)) {
    const index=volume.sourceIndex(axis,slices[axis]);
    state.slices[plane]=index;
    updateSliceLabel(plane);
  }
}
function invalidateViews() {
  for (const plane of Object.keys(planes)) {
    clearTimeout(state.timers[plane]);
    state.sequences[plane]=(state.sequences[plane]||0)+1;
  }
}
function scheduleView(plane) {
  clearTimeout(state.timers[plane]);
  state.timers[plane]=setTimeout(()=>renderPlane(plane),90);
}
function refreshViews() {
  if (state.cineMode) {
    if (!cinePlayback.playing) renderCineFrame(cinePlayback.position);
    return;
  }
  Object.keys(planes).forEach(scheduleView);
}
function renderHero() {
  if (!state.scan) return;
  $("hero-image").src=sliceUrl("axial",state.scan.focus[2],state.scan.has_prediction?"prediction":"ct");
  $("hero-image").alt="Axial CT for "+state.scan.name+"; "+state.scan.prediction_origin;
  $("hero-image").hidden=false; $("hero-placeholder").hidden=true;
  $("hero-case-label").textContent=state.scan.name;
  document.querySelector(".saved-tag").textContent=state.scan.prediction_origin;
}
function patientMetrics() {
  const report=state.scan?.measurements;
  const metrics=[
    ["Whole-liver volume",report?num(report.liver_ml):"—","mL","Includes tumor"],
    ["Tumor volume",report?num(report.tumor_ml):"—","mL","Label 2 volume"],
    ["Predicted components",report?num(report.lesion_count,0):"—","","26-connected regions"],
    ["Tumor burden",report && report.tumor_burden_percent!=null?pct(report.tumor_burden_percent/100):"—","","Tumor / whole liver"]
  ];
  document.querySelectorAll(".patient-metrics").forEach(container=>container.innerHTML=metrics.map(item=>
    '<article class="metric-card"><span>'+item[0]+'</span><strong>'+item[1]+
    (item[2]?'<span> '+item[2]+'</span>':"")+'</strong><small>'+item[3]+'</small></article>').join(""));
}
function renderMeasurements() {
  const report=state.scan?.measurements;
  $("lesion-rows").innerHTML=state.scan?.lesions.length ? state.scan.lesions.map(item=>
    "<tr><td><strong>Component "+item.id+"</strong></td><td>"+num(item.volume_ml)+" mL</td><td>"+
    num(item.max_bbox_mm)+" mm</td><td><button class='button secondary' data-focus='"+item.id+
    "'>Focus</button></td></tr>").join("") :
    '<tr><td colspan="4">'+(report?"No tumor component in this segmentation. An empty mask does not exclude disease.":"Load a segmentation or run the model to see measurements.")+"</td></tr>";
  if (!report) $("observations").innerHTML="<p>No segmentation is available yet. Run the model or load a labeled CT example.</p>";
  else if (!state.scan.lesions.length) $("observations").innerHTML="<p>The current mask contains no predicted tumor component. This may represent a model miss; it does not establish absence of disease.</p>";
  else {
    const largest=state.scan.lesions.reduce((a,b)=>a.volume_ml>b.volume_ml?a:b);
    $("observations").innerHTML="<p>The current mask contains <strong>"+report.lesion_count+
      " connected tumor region"+(report.lesion_count===1?"":"s")+"</strong>, totaling <strong>"+
      num(report.tumor_ml)+" mL</strong>.</p><p>Predicted tumor occupies <strong>"+
      num(report.tumor_burden_percent)+"%</strong> of segmented whole-liver volume.</p><p>The largest predicted component is "+
      num(largest.volume_ml)+" mL, with maximum box extent "+num(largest.max_bbox_mm)+" mm.</p>";
  }
}
function renderProvenance() {
  if (!state.scan) return;
  const scan=state.scan, report=scan.measurements||{};
  const rows=[
    ["Prediction origin",scan.prediction_origin],["Scan dimensions",scan.shape.join(" × ")+" voxels"],
    ["Voxel spacing",scan.spacing.map(n=>num(n,3)).join(" × ")+" mm"],
    ["Frozen settings",report.model_sha256?"Voxel 0.50 / component seed 0.90, no TTA":"Imported or pending; model settings not established"],
    ["V2 model SHA-256",report.model_sha256||"Not applicable"],
    ["Liver locator SHA-256",report.stage1_sha256||"Not applicable"],
    ["Training step",report.training_step??"Not applicable"],
    ["Prediction runtime",report.runtime_seconds==null?"Not applicable":num(report.runtime_seconds)+" seconds (generation environment)"]
  ];
  $("provenance").innerHTML='<div class="provenance-grid">'+rows.map(row=>'<div><span>'+row[0]+
    '</span><strong class="'+(row[0].includes("SHA")?"mono":"")+'">'+esc(row[1])+"</strong></div>").join("")+"</div>";
}
function renderDownloads() {
  const formats=[
    ["NIFTI / 3D LABELS","Segmentation mask","Original CT grid; 0 background, 1 liver parenchyma, 2 tumor.","nifti","Download NIfTI"],
    ["JSON / MEASUREMENTS + PROVENANCE","Full analysis data","Physical measurements, component details, source and available model fingerprints.","json","Download JSON"],
    ["CSV / COMPONENT TABLE","Lesion volumes","One row per connected region, with volume and maximum bounding-box extent.","csv","Download CSV"],
    ["PDF / CURRENT PREDICTION","Illustrated scan report","Three predicted-mask views, volume measurements, definitions and provenance.","pdf","Download scan PDF"]
  ];
  $("scan-downloads").innerHTML=formats.map(item=>'<article class="card"><span class="file-type">'+item[0]+
    "</span><h2>"+item[1]+"</h2><p>"+item[2]+'</p><a class="button secondary" '+
    (state.scan?.has_prediction?'href="/api/cases/'+state.scan.id+'/download/'+item[3]+'" download':'aria-disabled="true" tabindex="-1"')+
    ">"+icon("download")+item[4]+"</a></article>").join("");
}
function setCase(scan) {
  cinePlayback.pause();
  cancelCineLoad();
  state.cineVolume=null;
  setCineMode(false);
  invalidateViews();
  state.scan=scan; $("global-error").hidden=true;
  $("open-cine").href="/cine/?case="+encodeURIComponent(scan.id);
  Object.entries(planes).forEach(([plane,axis])=>{
    state.slices[plane]=scan.focus[axis];
    const slider=$("slice-"+plane); slider.max=scan.shape[axis]-1;
    slider.value=state.slices[plane]; slider.disabled=false; updateSliceLabel(plane);
  });
  resetCinePosition();
  document.querySelectorAll(".active-case").forEach(el=>el.textContent=scan.name);
  $("case-status").innerHTML="<strong>"+esc(scan.name)+'</strong><span class="origin-badge">'+esc(scan.prediction_origin)+
    "</span><span>"+scan.shape.join(" × ")+" voxels</span>"+
    (scan.source==="saved"?"<span>Saved result; Run segmentation performs a fresh computation.</span>":"");
  controls(); patientMetrics(); renderMeasurements(); renderProvenance(); renderDownloads(); renderHero(); refreshViews();
}
async function loadExample(identifier) {
  if (state.loading) return;
  state.loading=true; controls();
  $("case-status").innerHTML='<span class="spinner"></span> Decoding CT and saved masks. Larger volumes can take a moment…';
  try { setCase(await api("/api/examples/"+encodeURIComponent(identifier)+"/load",{method:"POST"})); }
  catch (e) {
    error("Could not load this example: "+e.message);
    $("case-status").textContent=state.scan?"Previous scan remains active: "+state.scan.name:"No scan loaded. Choose an example and retry.";
    $("hero-placeholder").textContent="Example could not be loaded. Retry in Scan workspace.";
  } finally { state.loading=false; controls(); }
}
function focus(center) {
  if (!state.scan) return;
  cinePlayback.pause();
  cancelCineLoad();
  setCineMode(false);
  Object.entries(planes).forEach(([plane,axis])=>{
    state.slices[plane]=center[axis]; $("slice-"+plane).value=center[axis]; updateSliceLabel(plane);
  });
  resetCinePosition();
  invalidateViews();
  $("overlay-source").value="prediction";
  location.hash="workspace"; refreshViews(); overlayNote();
}
function overlayNote() {
  const source=$("overlay-source").value;
  $("overlay-note").textContent=source==="reference"?
    "Viewing the expert reference. Measurements and exports still describe the model prediction.":
    source==="ct"?"Viewing CT only. The prediction and measurements are unchanged.":
    "Viewing the prediction. Teal is liver parenchyma; amber is tumor. Measurements and exports describe this prediction.";
}
async function startPrediction() {
  if (!state.scan || state.job) return;
  const requestedCase=state.scan.id;
  try {
    const job=await api("/api/cases/"+requestedCase+"/predict",{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({device:$("compute").value})
    });
    state.job={id:job.id,started:Date.now(),requestedCase}; controls(); pollJob();
  } catch(e) { toast("Inference could not start: "+e.message); }
}
async function pollJob() {
  const active=state.job; if(!active) return;
  $("job-status").hidden=false;
  try {
    const job=await api("/api/jobs/"+active.id);
    const elapsed=Math.max(0,Math.round(Date.now()/1000-(job.started_at||job.created_at)));
    if (job.status==="completed") {
      state.job=null;
      const resultUrl="/?prediction="+encodeURIComponent(job.result.id)+"#workspace";
      $("job-status").innerHTML="<strong>Fresh local inference completed.</strong> "+
        (state.scan?.id!==active.requestedCase?"A new scan was selected during inference. ":"")+
        '<a class="button secondary" href="'+resultUrl+'">Open new prediction</a>';
      if (state.scan?.id===active.requestedCase) setCase(job.result);
      toast("Fresh prediction ready. Exports now include its provenance."); controls(); return;
    }
    if (job.status==="failed") {
      state.job=null; $("job-status").textContent="Inference stopped: "+job.error; controls(); return;
    }
    $("job-status").innerHTML='<span class="spinner"></span><div><strong>'+esc(job.stage)+"</strong><br>"+
      Math.floor(elapsed/60)+"m "+String(elapsed%60).padStart(2,"0")+
      "s elapsed. CPU inference may take several minutes. You can continue using the other tabs.</div>";
    setTimeout(pollJob,1500);
  } catch(e) {
    $("job-status").textContent="Cannot check inference status: "+e.message+" Retrying…";
    setTimeout(pollJob,4000);
  }
}
function renderEvaluation() {
  const b=state.project.model?.external_evaluation.candidate_summary, a=state.project.v1_control;
  if (!a || !b) return;
  const rows=[
    ["Mean patient liver Dice",pct(a.liver_positive_case_dice.mean),pct(b.liver_positive_case_dice.mean)],
    ["Mean patient tumor Dice",pct(a.tumor_positive_case_dice.mean),pct(b.tumor_positive_case_dice.mean)],
    ["Overall lesions detected","50 / 78","62 / 78"],
    ["Sub-10-mm lesions detected","9 / 21 (42.86%)","13 / 21 (61.90%)"],
    ["Lesion precision",pct(a.lesion_precision),pct(b.lesion_precision)],
    ["Lesion F1",pct(a.lesion_f1),pct(b.lesion_f1)],
    ["False positives / patient",num(a.false_positive_lesions_per_patient),num(b.false_positive_lesions_per_patient)]
  ];
  $("evaluation-rows").innerHTML=rows.map(row=>"<tr><td>"+row[0]+"</td><td>"+row[1]+"</td><td><strong>"+row[2]+"</strong></td></tr>").join("");
  const frozen=state.project.model.frozen_inference;
  $("model-details").innerHTML="<p><strong>Architecture:</strong> two coupled 2.5D ResNet34 attention U-Nets. "
    +"Locator: 320 pixels. Liver-ROI refinement: 448 pixels. Five-slice physical z context. "
    +"20 mm ROI context and 5 mm predicted-liver gate.</p><p><strong>Training:</strong> V1 60 epochs / "
    +"12,000 steps / 3.29 hours on T4; selected epoch 44. V2 40 epochs / 10,000 steps / 1.57 hours on T4; "
    +"selected epoch 32, step 8000. Confidence calibration compared six fixed settings on validation only.</p>"
    +"<p><strong>Frozen inference:</strong> voxel "+frozen.tumor_threshold.toFixed(2)+" / seed "+
    frozen.component_seed_threshold.toFixed(2)+". No TTA. No minimum-size deletion.</p>"
    +"<p><strong>V2 SHA-256:</strong><br><span class='mono'>"+esc(frozen.checkpoint_sha256)+"</span></p>"
    +"<p><strong>Locator SHA-256:</strong><br><span class='mono'>"+esc(frozen.coarse_sha256)+"</span></p>";
}
function renderGuide() {
  const guide=state.project.guide;
  $("quick-start").innerHTML=guide.quick_start.map(text=>"<li>"+esc(text)+"</li>").join("");
  $("privacy-copy").textContent=guide.privacy;
  $("limitations-copy").textContent=guide.limitations;
  $("tab-descriptions").innerHTML=guide.tabs.map(tab=>'<details class="guide-detail"><summary>'+esc(tab.title)+
    "</summary><div><p>"+esc(tab.purpose)+"</p><h3>What it shows</h3><ul>"+
    tab.shows.map(text=>"<li>"+esc(text)+"</li>").join("")+"</ul><h3>How to use it</h3><ol>"+
    tab.use.map(text=>"<li>"+esc(text)+"</li>").join("")+"</ol><p><strong>What it means:</strong> "+
    esc(tab.meaning)+"</p></div></details>").join("");
  $("troubleshooting").innerHTML=guide.troubleshooting.map(item=>'<details class="guide-detail"><summary>'+
    esc(item.problem)+"</summary><div><p>"+esc(item.answer)+"</p></div></details>").join("");
  $("measurement-definitions").innerHTML=guide.metrics.slice(0,4).map(item=>
    '<article class="card"><h3>'+esc(item.name)+"</h3><p>"+esc(item.definition)+
    "</p><p>"+esc(item.interpretation)+"</p></article>").join("");
  renderGlossary("");
}
function renderGlossary(query) {
  const terms=state.project.guide.metrics.filter(item=>JSON.stringify(item).toLowerCase().includes(query.toLowerCase()));
  $("glossary").innerHTML=terms.length?terms.map(item=>'<details class="guide-detail"><summary>'+esc(item.name)+
    ' <span class="tag">'+esc(item.unit)+"</span></summary><div><p>"+esc(item.definition)+
    '</p><div class="formula">'+esc(item.formula)+"</div><p>"+esc(item.interpretation)+"</p></div></details>").join(""):
    '<p class="muted">No matching terms. Try a different word.</p>';
}
async function upload(event) {
  event.preventDefault(); if(state.loading)return;
  const file=$("ct-file").files[0]; if(!file)return;
  const mask=$("seg-file").files[0];
  if ([file,mask].some(item=>item&&item.size>512*1024*1024)) {toast("Each file must be 512 MB or smaller.");return;}
  const form=new FormData(); form.append("ct",file); if(mask)form.append("segmentation",mask);
  state.loading=true; controls();
  const submit=$("upload-form").querySelector('button[type="submit"]');submit.disabled=true;
  $("case-status").innerHTML='<span class="spinner"></span> Uploading locally and validating image geometry…';
  try {
    setCase(await api("/api/cases/upload",{method:"POST",body:form}));
    toast("CT loaded locally. "+(state.scan.has_prediction?"Imported segmentation ready.":"Run segmentation to create a prediction."));
  } catch(e) {error("CT could not be loaded: "+e.message);$("case-status").textContent=state.scan?"Previous scan remains active: "+state.scan.name:"No scan loaded.";}
  finally {state.loading=false;controls();submit.disabled=false;}
}
async function loadLinkedPrediction(identifier) {
  state.loading=true; controls();
  $("case-status").textContent="Opening the completed prediction…";
  try {
    const scan=await api("/api/cases/"+encodeURIComponent(identifier));
    $("overlay-source").value="prediction";
    overlayNote();
    setCase(scan);
    $("case-status").focus({preventScroll:true});
    $("case-status").scrollIntoView({block:"start"});
  } catch(e) {
    error("Could not open the prediction: "+e.message);
    $("case-status").textContent="Choose an example or upload a CT to continue.";
    $("hero-placeholder").textContent="Load a CT in Scan workspace.";
  } finally { state.loading=false; controls(); }
}
async function boot() {
  createViewers(); activateTab(); controls(); patientMetrics(); renderMeasurements(); renderDownloads();
  try {
    state.project=await api("/api/project");
    $("server-state").innerHTML='<span class="status-dot"></span>Local API connected';
    $("example-select").innerHTML=state.project.examples.map(item=>"<option value='"+esc(item.id)+"'>"+esc(item.id)+"</option>").join("");
    renderEvaluation(); renderGuide(); controls();
    const prediction=new URLSearchParams(location.search).get("prediction");
    if(prediction) loadLinkedPrediction(prediction);
    else if(state.project.examples.length) loadExample(state.project.examples[0].id);
    else {$("case-status").textContent="Upload a CT to begin."; $("hero-placeholder").textContent="Load a CT in Scan workspace.";}
  } catch(e) { error("The local API is unavailable: "+e.message+". Start run_website.py and reload this page.");$("server-state").textContent="API unavailable";$("server-state").classList.add("offline");}
}
window.addEventListener("hashchange",activateTab);
document.querySelector(".navigation").addEventListener("keydown",event=>{
  if (!["ArrowDown","ArrowUp","ArrowRight","ArrowLeft","Home","End"].includes(event.key)) return;
  event.preventDefault(); const tabs=[...document.querySelectorAll(".navigation [role=tab]")];
  let index=tabs.indexOf(document.activeElement);
  index=event.key==="Home"?0:event.key==="End"?tabs.length-1:
    (index+(["ArrowDown","ArrowRight"].includes(event.key)?1:-1)+tabs.length)%tabs.length;
  tabs[index].focus(); tabs[index].click();
});
$("load-example").onclick=()=>loadExample($("example-select").value);
$("toggle-upload").onclick=()=>{const hidden=$("upload-form").hidden;$("upload-form").hidden=!hidden;$("toggle-upload").setAttribute("aria-expanded",String(hidden));};
$("upload-form").addEventListener("submit",upload);
$("focus-tumor").onclick=()=>state.scan&&focus(state.scan.focus);
$("lesion-rows").addEventListener("click",event=>{const button=event.target.closest("[data-focus]");if(button){const item=state.scan.lesions.find(item=>item.id===Number(button.dataset.focus));if(item)focus(item.center);}});
$("overlay-source").onchange=()=>{overlayNote();refreshViews();};
$("run-model").onclick=startPrediction;
$("play-cine").onclick=toggleCine;
$("show-slice-sliders").onclick=()=>{
  cinePlayback.pause();
  for (const plane of Object.keys(planes)) $("slice-"+plane).value=state.slices[plane];
  setCineMode(false);
  refreshViews();
  $("play-cine").focus();
};
document.addEventListener("visibilitychange",()=>{if(document.hidden) cinePlayback.pause();});
["level","window","opacity"].forEach(id=>$(id).addEventListener("input",()=>{
  $(id+"-output").textContent=$(id).value+(id==="opacity"?"%":" HU");refreshViews();
}));
$("glossary-search").addEventListener("input",event=>state.project&&renderGlossary(event.target.value));
boot();

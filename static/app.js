const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let currentPage="overview",network=null,networkData=null,metricChart=null,pieChart=null,summary=null,communityData=[];
function toast(msg){const t=$("#toast");t.textContent=msg;t.classList.add("show");setTimeout(()=>t.classList.remove("show"),3200)}
async function api(url,opts={}){const r=await fetch(url,opts);let d={};try{d=await r.json()}catch{}if(!r.ok){const message=d.error||d.detail||"The request could not be completed.";console.error("API request failed:",url,r.status,d);throw new Error(message)}return d}
function goto(page){currentPage=page;$$(".page").forEach(p=>p.classList.toggle("active",p.id==="page-"+page));$$(".nav-item").forEach(b=>b.classList.toggle("active",b.dataset.page===page));const active=$(`[data-page="${page}"]`);const label=$("#current-page-label");if(label&&active)label.textContent=active.textContent.trim();if(page==="graph")loadGraph();if(page==="communities")loadCommunities();if(page==="users")loadUsers();if(window.innerWidth<=900)$("#app-sidebar")?.classList.remove("open");}
$$(".nav-item").forEach(b=>b.addEventListener("click",()=>goto(b.dataset.page)));
$$("[data-goto]").forEach(b=>b.addEventListener("click",()=>goto(b.dataset.goto)));
async function refresh(){summary=await api("/api/summary");if(!summary.loaded){["#m-users","#m-edges","#m-communities","#m-targets"].forEach(id=>$(id).textContent="—");$("#rows-pill").textContent="No dataset";drawInteractionPie(null);return;}const isSimilarity=summary.dataset_mode==="feature_similarity_graph";const metricLabels=$$(".metric-card .metric-top span");if(metricLabels[0])metricLabels[0].textContent=isSimilarity?"Records analysed":"Accounts analysed";if(metricLabels[1])metricLabels[1].textContent=isSimilarity?"Similarity links":"Interaction links";if(metricLabels[3])metricLabels[3].textContent=isSimilarity?"Labelled patterns":"Repeated targets";$("#m-users").textContent=(summary.users||0).toLocaleString();$("#m-edges").textContent=(summary.directed_edges||0).toLocaleString();$("#m-communities").textContent=summary.communities||0;$("#m-targets").textContent=isSimilarity?(summary.labelled_users||0):(summary.repeated_targets||0);$("#rows-pill").textContent=summary.rows.toLocaleString()+(summary.dataset_mode==="feature_similarity_graph"?" records":" interactions");drawInteractionPie(summary);if($("#dataset-profile"))$("#dataset-profile").innerHTML=`<div class="detail-kpis"><span>${summary.users||0} ${summary.dataset_mode==="feature_similarity_graph"?"records":"accounts"}</span><span>${summary.directed_edges||0} ${summary.dataset_mode==="feature_similarity_graph"?"similarity links":"directed links"}</span><span>${summary.labelled_interactions||0} labelled rows</span><span>${summary.labelled_users||0} labelled nodes</span></div><p class="muted">Dataset: ${esc(summary.dataset_name)} · ${esc(summary.dataset_mode||"")}</p><p class="muted">${esc(summary.graph_note||"")}</p>`;if(summary.dataset_mode==="feature_similarity_graph"){
 const gh=$("#page-graph .page-heading h1"),gp=$("#page-graph .page-heading p"),mh=$(".network-panel .panel-head h3");
 if(gh)gh.innerHTML="Content <span>Similarity Graph.</span>";
 if(gp)gp.textContent="Records are connected by similarity across the available dataset features. Inferred links are not observed user interactions.";
 if(mh)mh.textContent="Record similarity network";
}else{
 const gh=$("#page-graph .page-heading h1"),gp=$("#page-graph .page-heading p"),mh=$(".network-panel .panel-head h3");
 if(gh)gh.innerHTML="Interaction <span>Network.</span>";
 if(gp)gp.textContent="Directed graph representation of accounts and their observed interactions.";
 if(mh)mh.textContent="User interaction network";
 }
 renderMini();if(currentPage==="graph")loadGraph();if(currentPage==="communities")loadCommunities();if(currentPage==="users")loadUsers();}

function drawInteractionPie(data){const canvas=$("#interaction-pie");if(!canvas)return;if(pieChart)pieChart.destroy();if(!data||!data.labelled_interactions){$("#pie-summary").textContent="Upload a dataset with is_abusive labels to view this chart.";return;}const abusive=data.abusive_interactions||0;const normal=Math.max(0,data.labelled_interactions-abusive);pieChart=new Chart(canvas,{type:"pie",data:{labels:["Abusive","Non-abusive"],datasets:[{data:[abusive,normal],backgroundColor:["#b86d5b","#6f9078"],borderColor:["#fffefa","#fffefa"],borderWidth:2}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom",labels:{color:"#59665c",padding:16,usePointStyle:true,font:{size:11}}},tooltip:{callbacks:{label:c=>`${c.label}: ${c.raw} interactions`}}}}});$("#pie-summary").textContent=`${data.labelled_interactions} labelled interactions · ${abusive} abusive · ${normal} non-abusive`;}
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
let inspectedDataset=null,selectedDatasetFile=null;
const mapFields=[
 ["source_user","Source / initiating account","Optional · used when real interaction data exists"],
 ["target_user","Target / receiving account","Optional · otherwise a similarity graph is built automatically"]
];
const sidebarBackdrop=document.createElement("button");
sidebarBackdrop.type="button";
sidebarBackdrop.className="sidebar-backdrop";
sidebarBackdrop.setAttribute("aria-label","Close navigation");
document.querySelector(".app-shell")?.appendChild(sidebarBackdrop);
sidebarBackdrop.addEventListener("click",()=>$("#app-sidebar")?.classList.remove("open"));
$("#sidebar-toggle")?.addEventListener("click",()=>{
 const shell=document.querySelector(".app-shell");
 const sidebar=$("#app-sidebar");
 if(window.innerWidth<=900){sidebar.classList.toggle("open");}
 else{shell.classList.toggle("sidebar-collapsed");}
});
$("#browse-file").onclick=()=>$("#csv-file").click();
$("#csv-file").onchange=e=>{const f=e.target.files[0];if(f)inspectFile(f)};
const dz=$("#dropzone");dz.ondragover=e=>{e.preventDefault();dz.classList.add("drag")};dz.ondragleave=()=>dz.classList.remove("drag");dz.ondrop=e=>{e.preventDefault();dz.classList.remove("drag");if(e.dataTransfer.files[0])inspectFile(e.dataTransfer.files[0])};
async function inspectFile(file){
 selectedDatasetFile=file;$("#file-name").textContent=file.name+" · "+(file.size/1024/1024).toFixed(2)+" MB";
 const fd=new FormData();fd.append("file",file);
 $("#dataset-inspection").textContent="Reading and inspecting dataset…";$("#mapping-panel").classList.add("hidden");
 try{const d=await api("/api/dataset/inspect",{method:"POST",body:fd});showDatasetInspection(d);}
 catch(e){$("#dataset-inspection").textContent=e.message;toast(e.message)}
}
$("#import-url").onclick=async()=>{
 const url=$("#dataset-url").value.trim();if(!url){toast("Paste a public dataset URL first.");return}
 $("#dataset-inspection").textContent="Importing and inspecting remote dataset…";$("#mapping-panel").classList.add("hidden");
 try{const d=await api("/api/dataset/inspect-url",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({url})});selectedDatasetFile=null;showDatasetInspection(d);toast("Remote dataset inspected. Review the column mapping.");}
 catch(e){$("#dataset-inspection").textContent=e.message;toast(e.message)}
};
function showDatasetInspection(d){
 inspectedDataset=d;const p=d.profile||{};const stats=[
 ["Rows",p.row_count??0],["Columns",p.column_count??0],["Duplicate rows",p.duplicate_rows??0],
 ["Missing values",Object.values(p.missing_values||{}).reduce((a,b)=>a+b,0)]
 ];
 $("#rows-pill").textContent=(p.row_count??0).toLocaleString()+" records";
 $("#dataset-inspection").innerHTML=`<div class="profile-grid">${stats.map(x=>`<div class="profile-stat"><b>${Number(x[1]).toLocaleString()}</b><span>${esc(x[0])}</span></div>`).join("")}</div>
 <p class="muted">Dataset: <strong>${esc(d.source_url||selectedDatasetFile?.name||"Imported public dataset")}</strong></p>`;
 const cols=d.columns||[];const opts='<option value="">— Not available —</option>'+cols.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join("");
 $("#mapping-fields").innerHTML=mapFields.map(([key,label,hint])=>{const val=(p.suggested_mapping||{})[key]||"";return `<div class="mapping-field"><label for="map-${key}">${esc(label)}</label><select id="map-${key}" data-map-key="${key}">${opts}</select><span class="field-hint">${esc(hint)}</span></div>`}).join("");
 mapFields.forEach(([key])=>{const el=$("#map-"+key);el.value=(p.suggested_mapping||{})[key]||""});
 $("#mapping-panel").classList.remove("hidden");renderPreview(d);
}
$("#build-dataset").onclick=async()=>{
 if(!inspectedDataset){toast("Inspect a dataset first.");return}
 const mapping={};$$("[data-map-key]").forEach(el=>mapping[el.dataset.mapKey]||=el.value||null);
 const btn=$("#build-dataset");btn.disabled=true;$("#mapping-status").textContent="Validating columns and preparing analysis…";
 try{
  const d=await api("/api/upload",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({inspection_id:inspectedDataset.inspection_id,mapping})});
  // A newly activated dataset starts with a clean evidence form. Do not carry
  // descriptions, selected files or incident selections from the prior dataset.
  const evidenceForm=$("#evidence-form");
  if(evidenceForm)evidenceForm.reset();
  await refresh();renderPreview(d);
  // Refresh dataset-scoped incident/evidence lists when those pages are open.
  if(currentPage==="incidents"){await loadIncidents();await loadEvidence();}
  if(currentPage==="moderation"){await loadIncidents();await loadReviewQueue();}
  if(d.dataset_mode==="interaction_graph"){
   toast("Dataset loaded. Observed interaction graph constructed.");
   $("#mapping-status").textContent="Observed network ready · "+d.users+" accounts · "+d.directed_edges+" directed links";
  }else if(d.dataset_mode==="feature_similarity_graph"){
   toast("Dataset loaded. Feature-similarity graph constructed.");
   $("#mapping-status").textContent="Similarity graph ready · "+d.users+" records · "+d.directed_edges+" inferred links";
  }else{
   toast("Dataset loaded and analysed.");
   $("#mapping-status").textContent="Dataset analysis ready.";
  }
  $("#dataset-inspection").insertAdjacentHTML("beforeend",`<div class="profile-good">${esc(d.message||"Dataset successfully loaded.")}</div>`);
  if(d.dataset_mode==="feature_similarity_graph"){
   const note=document.createElement("p");note.className="muted";note.textContent="Graph interpretation: records are connected by similarity in their available features. These inferred links are not real user-to-user interactions.";$("#dataset-inspection").appendChild(note);
  }
 }catch(e){$("#mapping-status").textContent=e.message;toast(e.message)}
 finally{btn.disabled=false}
};
function renderPreview(d){const cols=d.columns||[];$("#preview-table").querySelector("thead").innerHTML="<tr>"+cols.map(c=>`<th>${esc(c)}</th>`).join("")+"</tr>";$("#preview-table").querySelector("tbody").innerHTML=(d.preview||[]).map(r=>"<tr>"+cols.map(c=>`<td>${esc(r[c])}</td>`).join("")+"</tr>").join("")}
async function getGraph(){return api("/api/graph?limit=500")}
function nodeColor(n){if(n.abuse_received_rate>=.5)return "#f0787d";return ["#67a7f5","#64c9c2","#a78bfa","#e7b66e","#70c69b","#7c91ad"][((n.community||1)-1)%6]}
async function renderNetwork(container,mini=false){
 const d=await getGraph();networkData=d;
 const nodes=d.nodes.map(n=>({
  id:n.id,label:n.label,
  title:summary?.dataset_mode==="feature_similarity_graph"?`${n.id}\nCommunity ${n.community}\nRecord label: ${n.label_value??"not available"}`:`${n.id}\nCommunity ${n.community}\nIncoming abuse rate: ${(n.abuse_received_rate*100).toFixed(1)}%`,
  color:{
   background:nodeColor(n),
   border:"#ffffff",
   highlight:{background:"#fff1c7",border:"#243b53"},
   hover:{background:"#ffffff",border:"#243b53"}
  },
  size:mini?13:Math.max(14,Math.min(25,13+Math.sqrt(n.volume)*1.15)),
  font:{
   color:"#17212b",size:mini?10:13,face:"Arial",
   strokeWidth:4,strokeColor:"#ffffff",
   vadjust:-2
  },
  borderWidth:2,
  shadow:!mini?{enabled:true,color:"rgba(25,40,55,0.16)",size:5,x:0,y:2}:false
 }));
 const edges=d.edges.map(e=>({
  from:e.from,to:e.to,
  title:`${e.label} · labelled abusive interactions: ${e.abusive}`,
  // Keep links visibly weighted without allowing high-volume edges to dominate.
  width:mini?1.05:Math.min(3.2,1.9+Math.log1p(Math.max(1,e.value))*.25),
  color:{
   color:e.abusive>0?"#c36b72":"#8795a3",
   opacity:mini?.2:(e.abusive>0?.43:.31),
   highlight:"#34495e",
   hover:"#34495e"
  },
  arrows:{to:{enabled:!mini,scaleFactor:.36,type:"arrow"}},
  smooth:{enabled:true,type:"continuous",roundness:.16},
  selectionWidth:1.7,
  hoverWidth:1.6
 }));
container.innerHTML="";
 const net=new vis.Network(container,{
  nodes:new vis.DataSet(nodes),edges:new vis.DataSet(edges)
 },{
  autoResize:true,
  interaction:{
   hover:true,hoverConnectedEdges:true,
   navigationButtons:!mini,keyboard:!mini,
   multiselect:false,selectConnectedEdges:false
  },
  physics:{
   enabled:true,
   stabilization:{enabled:true,iterations:mini?100:350,updateInterval:25,fit:true},
   barnesHut:{
    gravitationalConstant:-12500,
    centralGravity:.12,
    springLength:mini?125:185,
    springConstant:.022,
    damping:.34,
    avoidOverlap:.85
   },
   maxVelocity:35,
   minVelocity:.5,
   timestep:.5
  },
  nodes:{shape:"dot",chosen:{node:(values)=>{values.borderColor="#243b53";values.borderWidth=3;}}},
  edges:{smooth:{enabled:true},selectionWidth:1.5}
 });
 net.once("stabilizationIterationsDone",()=>{
  net.fit({animation:mini?false:{duration:450,easingFunction:"easeInOutQuad"}});
 });
 if(!mini){
  network=net;
  net.on("click",async p=>{if(p.nodes.length)showNode(p.nodes[0])});
 }
 return net;
}
async function renderMini(){try{await renderNetwork($("#mini-graph"),true)}catch{}}
async function loadGraph(){try{const d=await getGraph();$("#fit-graph").disabled=false;const f=$("#community-filter");const ids=[...new Set(d.nodes.map(n=>n.community))].sort((a,b)=>a-b);f.innerHTML='<option value="all">All communities</option>'+ids.map(i=>`<option value="${i}">Community ${i}</option>`).join("");await renderNetwork($("#network-canvas"));}catch(e){$("#fit-graph").disabled=true;$("#network-canvas").innerHTML=`<div class="empty-state"><b>${esc(e.message)}</b></div>`}}
$("#fit-graph").onclick=()=>{if(network)network.fit({animation:{duration:500,easingFunction:"easeInOutQuad"}})};
$("#community-filter").onchange=()=>{if(!network||!networkData)return;const c=$("#community-filter").value;network.body.data.nodes.update(networkData.nodes.map(n=>({id:n.id,hidden:c!=="all"&&String(n.community)!==c})))};
async function showNode(id){try{const d=await api("/api/explain/"+encodeURIComponent(id));$("#node-detail").innerHTML=`<div class="detail-content"><div><div class="eyebrow">${d.graph_type==="feature_similarity_graph"?"RECORD ANALYSIS":"ACCOUNT EVIDENCE"}</div><h3>${esc(id)}</h3><div class="detail-kpis"><span>Community ${d.community??"—"}</span><span>In degree ${d.features.in_degree}</span><span>Out degree ${d.features.out_degree}</span><span>PageRank ${d.features.pagerank.toFixed(4)}</span></div><h4 style="margin-top:17px">Supporting indicators</h4><ul class="evidence-list">${d.evidence.map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div><div><h4>${d.graph_type==="feature_similarity_graph"?"Most similar records":"Strongest incoming connections"}</h4>${d.incoming.map(x=>`<p class="muted">${esc(x.user)} · ${d.graph_type==="feature_similarity_graph"?"similarity":""} ${x.weight} ${d.graph_type==="feature_similarity_graph"?"":"interactions"}</p>`).join("")||'<p class="muted">No incoming links.</p>'}<h4>${d.graph_type==="feature_similarity_graph"?"Related records":"Strongest outgoing connections"}</h4>${d.outgoing.map(x=>`<p class="muted">${esc(x.user)} · ${d.graph_type==="feature_similarity_graph"?"similarity":""} ${x.weight} ${d.graph_type==="feature_similarity_graph"?"":"interactions"}</p>`).join("")||'<p class="muted">No outgoing links.</p>'}</div></div><p class="muted">${esc(d.disclaimer)}</p>`}catch(e){toast(e.message)}}
async function loadCommunities(){try{const [cs,ts]=await Promise.all([api("/api/communities"),api("/api/targets")]);communityData=cs;const isSimilarity=summary?.dataset_mode==="feature_similarity_graph";if(isSimilarity){const h=$("#page-communities .page-heading h1"),p=$("#page-communities .page-heading p");if(h)h.innerHTML="Similarity <span>Clusters.</span>";if(p)p.textContent="Groups of records connected by similar available features. These are not groups of coordinated accounts.";$("#target-list").innerHTML='<div class="empty-inline">Repeated-target analysis is not applicable because this dataset has no observed account-to-account interactions.</div>';$("#burst-list").innerHTML='<div class="empty-inline">Interaction burst analysis requires real account links and timestamps.</div>';$("#target-count").textContent="Not applicable";}else{const h=$("#page-communities .page-heading h1"),p=$("#page-communities .page-heading p");if(h)h.innerHTML="Communities <span>&amp; Targets.</span>";if(p)p.textContent="See which accounts form connected groups, which accounts receive repeated abusive interactions, and when those interactions occur.";$("#target-count").textContent=ts.repeated_targeting.length+" flags";}$("#community-count").textContent=cs.length+" groups";$("#community-list").innerHTML=cs.map(c=>`<div class="community-card"><div class="community-top"><b>Community ${c.community}</b><span>${c.members} ${isSimilarity?"records":"accounts"}</span></div><div class="community-stats"><span>${c.internal_interactions} ${isSimilarity?"similarity links":"internal interactions"}</span><span>${(c.mean_abuse_received*100).toFixed(1)}% ${isSimilarity?"mean positive-label rate":"mean incoming abuse label rate"}</span></div><div class="member-list">${c.top_users.map(u=>`<span class="tag">${esc(u)}</span>`).join("")}</div></div>`).join("")||"No communities";if(!isSimilarity)$("#target-list").innerHTML=ts.repeated_targeting.map(t=>`<div class="target-card"><b>${esc(t.target_user)}</b><p><strong>${t.distinct_sources}</strong> distinct sources · <strong>${t.abusive_interactions}</strong> abusive interactions · ${(t.abuse_rate*100).toFixed(1)}% of labelled interactions abusive</p></div>`).join("")||'<div class="empty-inline">No target met the current review thresholds, or abuse labels are unavailable.</div>';if(!isSimilarity)$("#burst-list").innerHTML=ts.temporal_bursts.map(b=>`<div class="target-card"><b>${esc(b.target_user)}</b><p>${b.max_abusive_in_window} abusive interactions in one ${b.window} window.</p></div>`).join("")||'<div class="empty-inline">No timestamped abusive burst met the minimum threshold.</div>'}catch(e){toast(e.message)}}
async function loadUsers(){try{const isSimilarity=summary?.dataset_mode==="feature_similarity_graph";const h=$("#page-users .page-heading h1"),p=$("#page-users .page-heading p");if(h)h.innerHTML=isSimilarity?"Record <span>Analysis.</span>":"Account <span>Investigation.</span>";if(p)p.textContent=isSimilarity?"Inspect record-level graph features, similarity connections and available dataset labels.":"Account activity, network position and evidence supporting further review.";const q=encodeURIComponent($("#user-search").value||"");const us=await api("/api/users?q="+q+"&limit=150");$("#users-table tbody").innerHTML=us.map(u=>`<tr><td>${esc(u.user_id)}</td><td>${u.community??"—"}</td><td>${u.in_degree}</td><td>${u.out_degree}</td><td>${(u.abuse_received_rate*100).toFixed(1)}%</td><td>${(u.abuse_sent_rate*100).toFixed(1)}%</td><td>${u.pagerank.toFixed(4)}</td><td><button class="inspect-btn" data-user="${esc(u.user_id)}">Inspect</button></td></tr>`).join("")||'<tr><td colspan="8">No matching users.</td></tr>';$$("[data-user]").forEach(b=>b.onclick=()=>userExplain(b.dataset.user))}catch(e){$("#users-table tbody").innerHTML=`<tr><td colspan="8">${esc(e.message)}</td></tr>`}}
$("#user-search").oninput=()=>{clearTimeout(window.searchTimer);window.searchTimer=setTimeout(loadUsers,220)};
async function userExplain(id){try{const d=await api("/api/explain/"+encodeURIComponent(id));$("#user-explanation").innerHTML=`<div class="eyebrow">INVESTIGATION SUMMARY</div><h3>${esc(id)}</h3><div class="detail-kpis">${Object.entries(d.features).slice(0,7).map(([k,v])=>`<span>${k.replaceAll("_"," ")}: ${Number(v).toFixed(3)}</span>`).join("")}</div><ul class="evidence-list">${d.evidence.map(x=>`<li>${esc(x)}</li>`).join("")}</ul><p class="muted">${esc(d.disclaimer)}</p>`}catch(e){toast(e.message)}}
$("#train-models").onclick=async()=>{const btn=$("#train-models");btn.disabled=true;$("#training-status").style.display="block";$("#training-status").textContent="Checking available labels and preparing graph learning…";try{const d=await api("/api/train?epochs="+$("#epochs").value,{method:"POST"});renderModels(d);if(d._split.mode==="unlabelled"){$("#training-status").textContent=`Unlabelled graph learning complete · ${d._split.train_edges} training links · ${d._split.test_edges} held-out links. This evaluates link reconstruction, not abusive-account classification.`;}else{$("#training-status").textContent=`Supervised account classification complete · ${d._split.train_users} training accounts · ${d._split.test_users} test accounts · seed ${d._split.seed}`;}toast("GNN training completed.");}catch(e){$("#training-status").textContent=e.message;toast(e.message)}finally{btn.disabled=false}};
function renderModels(d){
 const empty=$("#metrics-empty");if(empty)empty.hidden=true;
 const unsupervised=d._split?.mode==="unlabelled";
 const names=unsupervised?["GCN","GAT","GraphSAGE"]:["GCN","GAT","GraphSAGE","Random Forest"];
 const metricsTitle=$("#metrics-title");
 if(metricsTitle)metricsTitle.textContent=unsupervised?"Held-out link prediction comparison":"Account classification performance";
 const confusionTitle=$("#confusion-title");
 if(confusionTitle)confusionTitle.textContent=unsupervised?"Link prediction confusion matrices":"Account classification confusion matrices";
 const metricDefs=$("#metric-defs");
 if(metricDefs)metricDefs.innerHTML=unsupervised
   ? "<p><b>Precision</b> · Share of predicted links that were observed in the held-out set.</p><p><b>Recall</b> · Share of held-out observed links recovered by the model.</p><p><b>F1-score</b> · Harmonic mean of link precision and recall.</p><p><b>ROC-AUC / PR-AUC</b> · Ranking quality for observed versus sampled unobserved links.</p>"
   : "<p><b>Precision</b> · Correct positive predictions among all positive predictions.</p><p><b>Recall</b> · Correctly identified abusive accounts among all actual abusive accounts.</p><p><b>F1-score</b> · Harmonic mean of precision and recall.</p><p><b>PR-AUC</b> · Area under the precision-recall curve.</p>";
 const cardNames=unsupervised?["GCN","GAT","GraphSAGE"]:names;
 $("#model-grid").innerHTML=cardNames.map(n=>{const r=d[n];return `<div class="model-card completed"><span class="model-type">${n==="Random Forest"?"CLASSICAL BASELINE":(unsupervised?"SELF-SUPERVISED GNN":"GRAPH MODEL")}</span><h3>${n}</h3><p>${unsupervised?`Link prediction · AUC ${(r.roc_auc*100).toFixed(1)}%<br>PR-AUC ${(r.pr_auc*100).toFixed(1)}%`: `Accuracy <b>${(r.accuracy*100).toFixed(1)}%</b> · F1 <b>${(r.f1*100).toFixed(1)}%</b><br>Precision ${(r.precision*100).toFixed(1)}% · Recall ${(r.recall*100).toFixed(1)}%`}</p><span class="model-state">TRAINED · ${r.epochs??"—"} EPOCHS</span></div>`}).join("");
 if(unsupervised){$("#model-grid").insertAdjacentHTML("beforeend",`<div class="model-card"><span class="model-type">NOT RUN</span><h3>Random Forest</h3><p>Requires labelled accounts for supervised classification.</p><span class="model-state">ACCOUNT LABELS NOT AVAILABLE</span></div>`);}
 const labs=unsupervised?["Accuracy","Precision","Recall","F1"]:["Accuracy","Precision","Recall","F1"];
 const sets=names.map(n=>({label:n,data:labs.map(k=>d[n][k.toLowerCase()]),borderWidth:1}));
 if(metricChart)metricChart.destroy();
 metricChart=new Chart($("#metrics-chart"),{type:"bar",data:{labels:labs,datasets:sets},options:{responsive:true,scales:{y:{min:0,max:1,ticks:{color:"#8ea1b8"},grid:{color:"#25364b"}},x:{ticks:{color:"#a7b7ca"},grid:{display:false}}},plugins:{legend:{labels:{color:"#aabbd0",font:{size:11}}}}}});
 const split=d._split||{};
 if(unsupervised){
   $("#split-info").innerHTML=`<div class="detail-kpis"><span>Training links ${split.train_edges}</span><span>Held-out links ${split.test_edges}</span><span>Accounts ${split.train_users}</span></div><p class="muted">${esc(split.note||"Self-supervised graph link prediction.")}</p><p class="muted">These scores measure how well the model reconstructs observed network links. They are not harassment-detection accuracy or proof of abusive behaviour.</p>`;
 }else{
   $("#split-info").innerHTML=`<div class="detail-kpis"><span>Train ${split.train_users}</span><span>Test ${split.test_users}</span><span>Labelled ${split.labelled_users}</span></div><p class="muted">Fixed seed ${split.seed}. ${esc(split.note||"Supervised account classification.")}</p><p class="muted">ROC-AUC / PR-AUC are only defined here when the held-out set contains both classes.</p>`;
 }
 $("#confusion-grid").innerHTML=names.map(n=>{const m=d[n].confusion_matrix;return `<div class="confusion-card"><h4>${n}</h4><div class="cm"><span>${m[0][0]}<small>TN</small></span><span>${m[0][1]}<small>FP</small></span><span>${m[1][0]}<small>FN</small></span><span>${m[1][1]}<small>TP</small></span></div></div>`}).join("");
 const candidatePanel=$("#structural-candidates");
 if(candidatePanel){
   if(unsupervised){
     const rows=d._structural_candidates||[];
     candidatePanel.hidden=false;
     candidatePanel.innerHTML=`<div class="panel-head"><div><h3>Structural review candidates</h3><p>Accounts whose observed links were less well reconstructed by the self-supervised GNNs. This is a network-structure cue, not an abuse score.</p></div></div>${rows.length?`<div class="table-wrap"><table><thead><tr><th>Account</th><th>Structural anomaly score</th><th>Interpretation</th></tr></thead><tbody>${rows.map(x=>`<tr><td>${esc(x.user_id)}</td><td>${Number(x.structural_anomaly_score).toFixed(4)}</td><td>${esc(x.interpretation)}</td></tr>`).join("")}</tbody></table></div>`:'<p class="muted">No structural candidates were produced.</p>'}`;
   }else{candidatePanel.hidden=true;candidatePanel.innerHTML="";}
 }
}

(async()=>{try{await api("/api/health");await refresh()}catch(e){toast("Backend not reachable. Start the server using the run commands.")}})();


// Safety & response centre
async function loadSafetyCentre(){
  try{
    const active=await api("/api/summary");
    const pageDescription=$("#page-safety .page-heading p");
    const sectionHeads=$$("#page-safety .section-head");
    const heading=sectionHeads[0]?.querySelector("h2");
    const pill=sectionHeads[0]?.querySelector(".pill");
    const protectionHeading=sectionHeads[1]?.querySelector("h2");
    if(active.dataset_mode==="feature_similarity_graph"){
      if(pageDescription)pageDescription.textContent="Review content records using the uploaded dataset labels. Account-level targeting requires real source and target account identifiers.";
      const result=await api("/api/safety/content-review");
      if(heading)heading.textContent="Content records flagged for review";
      if(pill)pill.textContent="Text / feature classification";
      if(protectionHeading)protectionHeading.textContent="Account protection availability";
      if(result.available){
        const cards=(result.flagged_records||[]).map(r=>`<article class="campaign-card"><div class="campaign-title"><div><span class="eyebrow">DATASET RECORD ${esc(r.record_id)}</span><h3>Positive abuse label</h3></div><span class="pill">Label: ${r.label}</span></div><p>${esc(r.text||"No text field is available for this row.")}</p></article>`).join("");
        $("#campaign-list").innerHTML=`<div class="panel"><div class="detail-kpis"><span>${Number(result.total_rows).toLocaleString()} total records</span><span>${Number(result.labelled_rows).toLocaleString()} labelled records</span><span>${Number(result.flagged_count).toLocaleString()} positive / abusive labels</span><span>${Number(result.non_flagged_count).toLocaleString()} negative / non-abusive labels</span></div><p class="muted">Label column: <b>${esc(result.label_column)}</b>. Showing up to ${result.returned_records} positive examples from the uploaded dataset.</p></div>${cards||'<div class="empty-inline">No records have a positive abuse label in this dataset.</div>'}<p class="muted">${esc(result.note)}</p>`;
      }else{
        $("#campaign-list").innerHTML=`<div class="empty-inline">${esc(result.reason||"No usable content classification labels were detected.")}</div>`;
      }
      $("#protection-panel").innerHTML='<div class="empty-inline"><b>Account-level protection is not available for this dataset.</b><p>This file contains content and classification labels, but no source-user or target-user identifiers. The system can review labelled records, but it cannot identify affected accounts, repeated targeting, or recommend account-specific actions without genuine account interaction fields.</p></div>';
      return;
    }
    if(pageDescription)pageDescription.textContent="Review accounts receiving repeated abusive interactions and practical protection steps.";
    if(heading)heading.textContent="Accounts needing review";
    if(pill)pill.textContent="Based on uploaded dataset";
    if(protectionHeading)protectionHeading.textContent="Protection recommendations";
    $("#protection-panel").innerHTML='<div class="empty-inline">Select an account above to see its incoming interaction pattern and specific recommendations.</div>';
    const campaigns=await api("/api/safety/campaigns");
    const list=$("#campaign-list");
    list.innerHTML=campaigns.length?campaigns.map(c=>`
      <article class="campaign-card">
        <div class="campaign-title">
          <div><span class="eyebrow">${esc(c.campaign_id)}</span><h3>${esc(c.target_user)}</h3></div>
          <span class="pill">${c.participants} distinct accounts</span>
        </div>
        <p>${c.abusive_interactions} labelled abusive interactions · ${(c.abuse_rate*100).toFixed(1)}% of labelled interactions</p>
        <div class="campaign-actions">
          <button class="btn secondary small" data-protect="${esc(c.target_user)}">View account recommendations</button>
          <button class="btn primary small" data-create-campaign="${esc(c.campaign_id)}">Create incident</button>
        </div>
      </article>`).join(""):'<div class="empty-inline">No repeated-targeting patterns were found in the current labelled interactions. This does not prove that harassment is absent.</div>';
    campaigns.forEach(c=>{
      const create=$(`[data-create-campaign="${CSS.escape(c.campaign_id)}"]`);
      if(create)create.onclick=async()=>{
        create.disabled=true;
        try{
          const item=await api("/api/safety/incidents",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...c,priority:c.participants>=5?"Priority review":"Review"})});
          toast("Incident "+item.incident_id+" created.");
          await loadIncidents(); await loadEvidence();
          goto("incidents");
        }catch(e){toast(e.message);create.disabled=false}
      };
      const protect=$(`[data-protect="${CSS.escape(c.target_user)}"]`);
      if(protect)protect.onclick=()=>loadProtection(c.target_user);
    });
  }catch(e){$("#campaign-list").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`}
}
async function loadProtection(target){
  try{
    const d=await api("/api/safety/protection/"+encodeURIComponent(target));
    const accountRows=(d.suspicious_accounts||[]).map(a=>`
      <tr><td><b>${esc(a.account_id)}</b></td><td>${a.abusive_interactions}</td><td>${a.total_interactions}</td><td><span class="pill">${esc(a.priority)}</span></td><td>${esc(a.recommendation)}</td></tr>`).join("");
    $("#protection-panel").innerHTML=`
      <div class="protection-head">
        <div><span class="eyebrow">SELECTED ACCOUNT</span><h3>${esc(d.target_user)}</h3>
        <p class="muted">${d.incoming_accounts} incoming accounts · ${d.abusive_interactions} labelled abusive interactions · ${(d.abuse_received_rate*100).toFixed(1)}% of labelled incoming interactions</p></div>
        <span class="pill">${d.repeated_targeting?"Repeated-targeting indicator":"Account review"}</span>
      </div>
      <h3 class="subsection-title">Accounts associated with abusive interactions</h3>
      ${accountRows?`<div class="table-wrap"><table><thead><tr><th>Account</th><th>Abusive interactions</th><th>Total interactions</th><th>Review level</th><th>Suggested next step</th></tr></thead><tbody>${accountRows}</tbody></table></div>`:'<p class="muted">No labelled abusive source accounts are available for this target.</p>'}
      <h3 class="subsection-title">Protection recommendations</h3>
      <div class="basic-safety-grid">${d.actions.map(a=>`<div><b>${esc(a.action)}</b><p>${esc(a.reason)}</p></div>`).join("")}</div>
      <p class="muted">${esc(d.disclaimer)}</p>
      <button class="btn primary small" data-protection-create="${esc(d.target_user)}">Create incident for ${esc(d.target_user)}</button>`;
    const create=$("#protection-panel [data-protection-create]");
    if(create)create.onclick=async()=>{
      create.disabled=true;
      try{
        const campaign=(await api("/api/safety/campaigns")).find(x=>x.target_user===d.target_user);
        if(!campaign)throw new Error("No labelled repeated-targeting case is available to create for this account.");
        const item=await api("/api/safety/incidents",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...campaign,priority:campaign.participants>=5?"Priority review":"Review"})});
        toast("Incident "+item.incident_id+" created.");await loadIncidents();goto("incidents");
      }catch(e){toast(e.message);create.disabled=false}
    };
  }catch(e){$("#protection-panel").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`}
}
async function loadIncidents(){
  try{
    const items=await api("/api/safety/incidents");
    const incidentOptions='<option value="">Select an incident</option>'+items.map(x=>`<option value="${esc(x.incident_id)}">${esc(x.incident_id)} · ${esc(x.target_user)}</option>`).join("");
    ["#evidence-incident-id"].forEach(id=>{
      const el=$(id);if(el){const previous=el.value;el.innerHTML=incidentOptions;if(items.some(x=>x.incident_id===previous))el.value=previous;}
    });
    $("#incident-list").innerHTML=items.length?items.map(x=>`
      <article class="incident-card">
        <div class="campaign-title"><div><span class="eyebrow">${esc(x.incident_id)} · ${esc(x.dataset_name||"Dataset not recorded")}</span><h3>${esc(x.target_user)}</h3></div><span class="pill">${esc(x.status)}</span></div>
        <p>${esc(x.summary)}</p>
        <div class="detail-kpis"><span>${(x.participating_users||[]).length} accounts involved</span><span>${(x.indicators||[]).length} analysis indicators</span></div>
        <details class="incident-details"><summary>View accounts and case details</summary>
          ${(x.source_details||[]).length?`<div class="table-wrap"><table><thead><tr><th>Account</th><th>Abusive interactions</th><th>Total interactions</th></tr></thead><tbody>${x.source_details.map(a=>`<tr><td>${esc(a.account_id)}</td><td>${a.abusive_interactions}</td><td>${a.total_interactions}</td></tr>`).join("")}</tbody></table></div>`:`<p><b>Accounts:</b> ${esc((x.participating_users||[]).join(", ")||"Not available")}</p>`}
          ${(x.indicators||[]).map(v=>`<p>${esc(v.name)}: <b>${esc(String(v.value))}${v.unit==="%"?"%":""}</b></p>`).join("")}
          ${(x.review_notes||[]).map(n=>`<p><b>Reviewer note:</b> ${esc(n.note)}</p>`).join("")}
        </details>
        <label class="status-field">Incident status
          <select data-incident-status="${esc(x.incident_id)}">
            ${["Newly detected","Under investigation","Action recommended","Resolved"].map(s=>`<option ${x.status===s?"selected":""}>${s}</option>`).join("")}
          </select>
        </label>
      </article>`).join(""):'<div class="empty-inline">No incidents yet. Create one from a detected account in Safety &amp; Protection.</div>';
    $$("[data-incident-status]").forEach(el=>el.onchange=async()=>{
      try{await api("/api/safety/incidents/"+encodeURIComponent(el.dataset.incidentStatus),{method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify({status:el.value})});toast("Incident status updated.");await loadIncidents();await loadReviewQueue();}
      catch(e){toast(e.message)}
    });
    await loadReviewQueue();
  }catch(e){
    $("#incident-list").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`;
    $("#moderation-list").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`;
  }
}
async function loadReviewQueue(){
  try{
    const [items,evidence]=await Promise.all([
      api("/api/safety/incidents"),
      api("/api/safety/evidence")
    ]);
    const pending=items.filter(x=>!["Resolved","Appealed"].includes(x.status));
    $("#moderation-list").innerHTML=pending.length?pending.map(x=>{
      const linked=evidence.filter(e=>e.incident_id===x.incident_id);
      const sourceRows=(x.source_details||[]).map(a=>
        `<tr><td>${esc(a.account_id)}</td><td>${a.abusive_interactions}</td><td>${a.total_interactions}</td></tr>`
      ).join("");
      const indicators=(x.indicators||[]).map(v=>
        `<p>${esc(v.name)}: <b>${esc(String(v.value))}${v.unit==="%"?"%":""}</b></p>`
      ).join("");
      const evidenceRows=linked.length?linked.map(e=>
        `<p class="review-evidence-item"><b>${esc(e.filename)}</b> — ${esc(e.description||"Supporting file")}
        <a href="/api/safety/evidence/${encodeURIComponent(e.stored_name)}/download">Download</a></p>`
      ).join(""):'<p class="muted">No supporting files have been uploaded for this incident.</p>';
      const pastNotes=(x.review_notes||[]).map(n=>
        `<p class="moderation-record"><b>${esc(n.decision||"Previous review")}:</b> ${esc(n.note)}</p>`
      ).join("");
      return `<article class="incident-card review-card">
        <div class="campaign-title">
          <div><span class="eyebrow">${esc(x.incident_id)}</span><h3>${esc(x.target_user)}</h3></div>
          <span class="pill">${esc(x.status)}</span>
        </div>
        <p>${esc(x.summary)}</p>
        <div class="detail-kpis">
          <span>${(x.participating_users||[]).length} accounts involved</span>
          <span>${linked.length} evidence files</span>
        </div>
        <details class="incident-details">
          <summary>View analysis and supporting evidence</summary>
          ${sourceRows?`<h4>Accounts involved</h4><div class="table-wrap"><table><thead><tr><th>Account</th><th>Abusive interactions</th><th>Total interactions</th></tr></thead><tbody>${sourceRows}</tbody></table></div>`:`<p>Account-level details are not available.</p>`}
          ${indicators?`<h4>Analysis indicators</h4>${indicators}`:""}
          <h4>Supporting evidence</h4>${evidenceRows}
          ${pastNotes?`<h4>Previous review notes</h4>${pastNotes}`:""}
        </details>
        <form class="human-review-form" data-human-review="${esc(x.incident_id)}">
          <label>Review recommendation
            <select name="review_decision" required>
              <option value="">Choose a recommendation</option>
              <option>Further investigation</option>
              <option>Recommend platform report</option>
              <option>No further action</option>
            </select>
          </label>
          <label>Reason for recommendation
            <textarea name="review_note" rows="2" required placeholder="Briefly explain what the analysis and evidence support."></textarea>
          </label>
          <button class="btn primary small" type="submit">Save review</button>
        </form>
      </article>`;
    }).join(""):'<div class="empty-inline">No cases currently require review. Create an incident from Safety &amp; Protection when a target needs further examination.</div>';
    $$("[data-human-review]").forEach(form=>form.onsubmit=async e=>{
      e.preventDefault();
      const payload=Object.fromEntries(new FormData(form).entries());
      payload.reviewer="Internal reviewer";
      try{
        await api("/api/safety/incidents/"+encodeURIComponent(form.dataset.humanReview),{
          method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)
        });
        toast("Review recommendation saved.");
        await loadIncidents();
        await loadReviewQueue();
      }catch(err){toast(err.message)}
    });
  }catch(e){
    $("#moderation-list").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`;
  }
}
async function loadEvidence(){
  try{
    const items=await api("/api/safety/evidence");
    $("#evidence-list").innerHTML=items.length?items.map(x=>`
      <article class="evidence-card"><div><b>${esc(x.filename)}</b>
      <p>${esc(x.evidence_id)} · ${esc(x.incident_id)}</p>
      <small>${esc(x.description||"Supporting file")} · ${Number(x.size_bytes).toLocaleString()} bytes</small>
      <a class="text-btn" href="/api/safety/evidence/${encodeURIComponent(x.stored_name)}/download">Download file</a>
      <code>SHA-256: ${esc(x.sha256)}</code></div></article>`).join(""):'<div class="empty-inline">No evidence uploaded yet.</div>';
  }catch(e){$("#evidence-list").innerHTML=`<div class="empty-inline">${esc(e.message)}</div>`}
}
$("#refresh-incidents").onclick=loadIncidents;
$("#refresh-evidence").onclick=loadEvidence;
$("#refresh-review").onclick=loadReviewQueue;
$("#evidence-form").onsubmit=async e=>{
  e.preventDefault();
  // Keep a stable reference: currentTarget is cleared by the browser after
  // the event handler yields at the first await.
  const form=e.currentTarget;
  const fd=new FormData(form);
  const submitButton=form.querySelector('button[type="submit"]');
  if(submitButton)submitButton.disabled=true;
  try{
    await api("/api/safety/evidence",{method:"POST",body:fd});
    form.reset();
    toast("Evidence uploaded successfully.");
    await loadEvidence();
  }catch(err){toast(err.message)}
  finally{if(submitButton)submitButton.disabled=false;}
};
const oldGoto=goto;
goto=function(page){
 oldGoto(page);
 if(page==="safety")loadSafetyCentre();
 if(page==="incidents"){loadIncidents();loadEvidence();}
 if(page==="moderation"){loadIncidents();loadReviewQueue();}
};

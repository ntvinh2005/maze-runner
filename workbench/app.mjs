import {advance,at,important,eventText,verify,COLORS,NAMES,MOVES} from "./replay.mjs";
import {cat,render} from "./paint.mjs";
import {follow} from "./follow.mjs";
import {cognitionAt,drawCognition} from "./cognition.mjs";
import {pace,presentationEvents,shot,timeline} from "./presentation.mjs";

const $=id=>document.getElementById(id);
const titles={arena:"The Arena",lab:"Training Lab",evolution:"Evolution Timeline",tournament:"Tournament",observatory:"Experiment Observatory"};
const esc=value=>String(value??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const pct=value=>value==null?"—":`${(100*value).toFixed(1)}%`;
const num=value=>value==null?"—":new Intl.NumberFormat("en",{maximumFractionDigits:3}).format(value);
const file=path=>path.split("/").map(encodeURIComponent).join("/");
const stamp=tick=>`T+${String(tick).padStart(3,"0")}`;
let index={}, replay, selected=0, cursor=0, playing=false, page, last=-1, lastClock=0;
let cuts=[],journalEvents=[];
let labTimer, routeVersion=0, replayVersion=0, compareClock;
const paths=new Map();

async function json(path){
  const response=await fetch(path,{cache:"no-store"});
  if(!response.ok)throw Error(`Could not load ${path} (HTTP ${response.status}).`);
  return response.json();
}
async function inventory(){
  try{index=await json("/api/artifacts");}catch{index=await json("/manifest.json");}
}
function error(message){
  $("error").hidden=!message;$("error").textContent=message??"";
}
function label(path){
  const parts=path.replaceAll("\\","/").split("/");
  if(parts.includes("balance")){
    const [r,a]=parts.at(-2).split("-").map(Number);
    return `${["Random","Local","Reference"][r]} vs ${["static","random","delay"][a]} · ${parts.at(-1).replace(".json","")}`;
  }
  return `${parts.at(-2).replaceAll("-"," ")} · ${parts.at(-1).replace(".json","")}`;
}
function options(list,display=label){
  return list.map(path=>`<option value="${esc(path)}">${esc(display(path))}</option>`).join("");
}
async function recording(path){
  if(!paths.has(path))paths.set(path,verify(await json("/"+file(path))));
  return paths.get(path);
}
function stats(items){
  return items.map(([key,value])=>`<div><dt>${esc(key)}</dt><dd>${esc(value)}</dd></div>`).join("");
}
function transport(){
  $("play").textContent=playing?"Ⅱ":"▶";
  $("play").setAttribute("aria-label",playing?"Pause":"Play");
}
function seek(value){
  if(!replay)return;
  cursor=Math.min(replay.frames.length,Math.max(0,value));
  last=-1;paint();
}
function toggle(){
  if(!replay)return;
  if(cursor>=replay.frames.length)seek(0);
  playing=!playing;transport();
}
async function load(path){
  const version=++replayVersion;
  playing=false;transport();error("");
  try{
    const data=await recording(path);
    if(version!==replayVersion)return;
    replay=data;cursor=0;last=-1;selected=0;
    $("empty").hidden=true;
    $("scrub").max=data.frames.length;
    $("admin-name").textContent=data.policies.admin;
    $("provenance").textContent=`SEED ${data.seed} / ${data.policies.runner.toUpperCase()}`;
    cuts=timeline(data);
    journalEvents=presentationEvents(data);
    const events=journalEvents.filter(e=>important.includes(e.kind)||e.kind==="replan");
    $("events").innerHTML=events.map(e=>`<li data-tick="${e.tick}"><button data-jump="${e.tick}"><time>${stamp(e.tick)}</time>${esc(eventText(e))}</button></li>`).join("");
    $("markers").innerHTML=events.filter(e=>e.kind!=="escape").map(e=>`<button data-jump="${e.tick}" title="${esc(eventText(e))}">${stamp(e.tick)} ${esc(e.kind.replaceAll("_"," "))}</button>`).join("");
    renderAgents();
    paint();
  }catch(ex){
    if(version!==replayVersion)return;
    replay=null;
    $("empty").hidden=false;
    $("empty").textContent="Recording unavailable";
    error(ex.message);
  }
}
function renderAgents(){
  $("agents").innerHTML=NAMES.slice(0,replay.rules.runners).map((name,i)=>`<button class="agent" data-agent="${i}" aria-pressed="${selected===i}"><canvas width="30" height="28" aria-hidden="true"></canvas><span>${name}</span><small>R0${i+1}</small></button>`).join("")+
    `<button class="agent" data-agent="-1" aria-pressed="${selected===-1}"><span style="color:var(--violet)">◈</span><span>Administrator</span></button>`;
  $("agents").querySelectorAll("canvas").forEach((canvas,i)=>cat(canvas.getContext("2d"),13,14,23,COLORS[i],i));
}
function inspect(whole,state){
  if(selected===-1){
    const decision=replay.events.findLast(e=>e.kind==="decision"&&e.tick<=whole);
    const probs=decision&&replay.frames[decision.tick]?.admin_probs;
    const list=decision?.choices?.map((pair,i)=>[`Action ${i}`,pair?`${pair[0].join(",")} → ${pair[1].join(",")}`:"No operation"]).slice(0,17)??[];
    $("inspection").innerHTML=`<h3>Global observation</h3><p>${esc(replay.policies.admin)}</p>
      <p>Legal choices ${decision?.legal??"—"} · selected ${decision?.action??"—"}</p>
      <details><summary>Recorded candidates</summary><dl>${stats(list)}</dl></details>
      ${probs?`<p class="muted">Selected action probability ${pct(probs[decision.action])}</p>`:""}`;
    return;
  }
  const i=selected;
  const frame=replay.frames[whole-1];
  const [y,x]=state.positions[i];
  const near=state.positions.flatMap(([a,b],j)=>j!==i&&!state.escaped[j]&&!state.eliminated?.[j]&&Math.abs(a-y)<=3&&Math.abs(b-x)<=3?[NAMES[j]]:[]);
  const probs=frame?.move_probs?.[i];
  const recent=replay.frames.slice(Math.max(0,whole-6),whole).map(f=>MOVES[f.move[i]]).join(" · ");
  const cognition=cognitionAt(replay,whole,i);
  const goal=cognition?.goal;
  const previousGoal=goal&&replay.cognition.goals.findLast(d=>d.agent===i&&d.tick<goal.tick);
  const cognitivePanel=cognition?`<div class="cognitive-card"><h4>RECORDED STRATEGY</h4>
    <p><b>${esc(goal?.goal[0])}</b> ${esc(goal?.goal[1]?.join(", "))} · ${whole-(goal?.tick??whole)}t elapsed</p>
    <p>Route ${cognition.snap.route.length} steps
    ${replay.cognition.interval&&goal?` · budget ${Math.max(0,replay.cognition.interval-(whole-goal.tick))}t`:""}</p>
    ${goal?.route_cost!=null?`<p>Cost ${num(goal.route_cost)} · threat evidence ${num(goal.route_risk)} · stale ${pct(goal.route_uncertainty)}</p>`:""}
    ${previousGoal?`<p>Previous · ${esc(previousGoal.goal[0])} · ${esc(previousGoal.reason)}</p>`:""}
    <details open><summary>Goal candidates</summary>
    ${goal?.candidates.map((candidate,j)=>`<div class="prob"><span>${esc(candidate[0])}</span><span>${esc(candidate[1].join(", "))}</span><span>${goal.probabilities?pct(goal.probabilities[j]):"—"}</span></div>`).join("")??""}</details>
    <details><summary>Memory events</summary>${cognition.snap.memory.events.slice(-8).reverse().map(([t,event,p])=>`<p>${stamp(t)} · ${esc(event)} · ${esc(p.join(", "))}</p>`).join("")}</details>
    ${goal&&whole>=goal.tick+goal.duration?`<p>Ended · ${esc(goal.reason)}</p>`:""}</div>`:
    '<p class="muted">Cognition · Not recorded</p>';
  const signalName=id=>replay.radio_labels?.[id]??(id||"Silence");
  const messages=(state.messages[i]??[]).flatMap((m,j)=>i!==j&&m?[`${NAMES[j]} · ${signalName(m)}`]:[]);
  const remembered=(state.inboxes?.[i]??[]).map(report=>{
    const age=state.tick-report.tick;
    const direction=report.cell
      ? [report.cell[0]-y,report.cell[1]-x].map((d,k)=>d?`${Math.abs(d)}${k===0?(d>0?"S":"N"):(d>0?"E":"W")}`:"").filter(Boolean).join(" ")||"here"
      : "";
    return `${NAMES[report.sender]} · ${signalName(report.kind)}${direction?` · last seen ${direction}`:""} · ${age}t ago`;
  });
  $("inspection").innerHTML=`<h3>${NAMES[i]} · ${state.escaped[i]?"Escaped":state.eliminated?.[i]?"Caught":"Active"}</h3>
    ${state.health?`<p>Health ${state.health[i]} / ${replay.rules.runner_health}</p>`:""}
    <p class="muted">${esc(replay.policies.runner)}</p>
    <canvas id="local" width="210" height="210" aria-label="7 by 7 local crop"></canvas>
    <p><b>Visible teammates</b><br>${near.join(", ")||"None"}</p>
    <p><b>Recent movement</b><br>${recent||"None yet"}</p>
    <p><b>Signal</b> ${replay.rules.communication?esc(signalName(state.signals[i])):"Disabled"}</p>
    ${replay.rules.communication?`<p><b>Received</b> ${esc(messages.join(", ")||"Silence")}</p>`:""}
    ${state.inboxes?`<details open><summary>Radio memory</summary>${remembered.length?remembered.map(text=>`<p>${esc(text)}</p>`).join(""):'<p class="muted">No recent reports</p>'}</details>`:""}
    ${cognitivePanel}
    ${probs?`<p><b>Movement probabilities</b></p>${probs.map((p,k)=>`<div class="prob"><span>${MOVES[k]}</span><meter value="${p}"></meter><span>${pct(p)}</span></div>`).join("")}`:""}`;
  render($("local"),replay,whole,{local:true,selected:i});
}
function paint(){
  if(!replay||page!=="arena")return;
  const whole=Math.floor(cursor);
  const cinematic=document.body.classList.contains("cinema");
  const mode=cinematic?"world":$("cognition-mode").value;
  if(mode!=="world"&&selected>=0){
    drawCognition($("maze"),replay,cursor,selected,mode);
  }else if($("camera").getAttribute("aria-pressed")==="true"&&selected>=0){
    follow($("maze"),replay,cursor,selected);
  }else{
    render($("maze"),replay,cursor,{selected,trails:$("trails").checked,vision:$("vision").checked,
      speech:$("speech").checked,shot:shot(replay,cursor,$("shot-mode").value,selected,cuts),replans:cuts});
  }
  if(last===whole)return;
  last=whole;
  const state=at(replay,whole);
  const escape=state.escaped.filter(Boolean).length;
  const eliminated=state.eliminated?.filter(Boolean).length??0;
  const day=Math.min(replay.rules.days,1+Math.floor(whole/replay.rules.ticks));
  const phaseTime=(state.night?replay.rules.ticks:replay.rules.ticks-(replay.rules.night_ticks??0))
    - whole%replay.rules.ticks;
  const items=[
    [state.night?"Night":"Day",`${day} / ${replay.rules.days}`],
    [replay.rules.night_ticks?(state.night?"Until dawn":"Until dusk"):"Time left",
      `${replay.rules.night_ticks?(whole===replay.rules.days*replay.rules.ticks?0:phaseTime):replay.rules.days*replay.rules.ticks-whole} ticks`],
    [state.eliminated?"Active / out / caught":"Active / escaped",
      `${replay.rules.runners-escape-eliminated} / ${escape}${state.eliminated?` / ${eliminated}`:""}`],
    ["Relics",`${replay.rules.artifacts-state.artifacts.length} / ${replay.rules.artifacts}`],
    ["Passage",state.open?"Open":state.solved?"Relics due":"Sealed"],
  ];
  $("hud").innerHTML=items.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join("");
  const shift=replay.events.findLast(e=>e.kind==="shift"&&e.tick<=whole);
  const decision=replay.events.findLast(e=>e.kind==="decision"&&e.tick<=whole);
  $("admin-stats").innerHTML=stats([["Edit budget",state.budget-Number(shift?.tick===whole)],["Last decision",decision?.action? `Shift #${decision.action}`:decision?"No operation":"—"],
    ["Last edit cost",shift?num(shift.cost):"—"],["Generation",replay.policies.generation??"—"],["Legal options",decision?.legal??"—"]]);
  $("scrub").value=whole;$("tick").textContent=`${whole} / ${replay.frames.length}`;
  $("events").querySelectorAll("li").forEach(row=>row.classList.toggle("pending",Number(row.dataset.tick)>whole));
  const event=journalEvents.findLast(e=>["night","dawn","shift","puzzle","patrol_hit","runner_eliminated","team_escape","team_defeat","timeout","artifact","replan"].includes(e.kind)&&e.tick<=whole);
  $("stinger").textContent=event&&whole-event.tick<6?eventText(event).toUpperCase():"";
  inspect(whole,state);
}
function animation(now){
  const dt=lastClock?Math.min(100,now-lastClock):0;
  lastClock=now;
  if(playing&&page==="arena"&&replay){
    const pacing=$("story-pace").checked?pace(cursor,cuts):1;
    cursor=advance(cursor,dt,+$("speed").value*pacing*.5,replay.frames.length);
    paint();
    if(cursor>=replay.frames.length){playing=false;transport();}
  }
  if(compareClock?.playing&&page==="evolution")compareClock.update(dt);
  requestAnimationFrame(animation);
}
function series(values,field,title){
  const data=values.map(field).filter(Number.isFinite);
  if(!data.length)return "";
  const high=Math.max(...data),low=Math.min(...data),range=high-low||1;
  const points=data.map((v,i)=>`${28+i/Math.max(1,data.length-1)*424},${105-(v-low)/range*78}`).join(" ");
  return `<div class="panel data"><h3>${esc(title)}</h3><svg class="chart" viewBox="0 0 480 132" role="img" aria-label="${esc(title)}">
    <path d="M28 21 V106 H452" fill="none" stroke="#64705a"/>
    <polyline points="${points}" fill="none" stroke="#d2b371" stroke-width="3"/>
    <circle cx="${28+(data.length>1?424:0)}" cy="${105-(data.at(-1)-low)/range*78}" r="4" fill="#d2b371"/>
    <text x="28" y="16" fill="#c4c6ad" font-size="12">${num(high)}</text>
    <text x="28" y="124" fill="#c4c6ad" font-size="12">${num(low)}</text>
  </svg></div>`;
}
async function lab(version){
  const other=$("other");
  if(!index.runs?.length){other.textContent="No local training runs. Start one from the CLI.";return;}
  other.innerHTML=`<div class="controls"><label>Run <select id="run-select">${options(index.runs,p=>p.split("/").at(-2))}</select></label></div><div id="run-data">Loading run…</div>`;
  const selection=$("run-select");
  selection.selectedIndex=Math.max(0,index.runs.findIndex(p=>p.includes("navigation-pilot")));
  async function read(){
    const path=selection.value;
    try{
      const run=await json("/"+file(path));
      const response=await fetch("/"+file(path.replace("run.json","metrics.jsonl")),{cache:"no-store"});
      const rows=response.ok?(await response.text()).trim().split("\n").filter(Boolean).map(line=>{
        try{return JSON.parse(line);}catch{return null;}
      }).filter(Boolean):[];
      if(version!==routeVersion||path!==selection.value)return;
      const metric=rows.at(-1);
      const values=metric??run.counters??{};
      $("run-data").innerHTML=`<div class="panel data"><span class="eyebrow">${esc(run.status)} / STAGE ${run.training.stage}</span>
        <h2>${esc(run.id)}</h2><dl class="cardstats">${stats([["Device",run.device],["Environment ticks",num(values.env_steps)],
        ["Agent transitions",num(values.agent_transitions)],["Admin decisions",num(values.admin_decisions)],
        ["Episodes",num(values.episodes)],["Generation",values.generation??"—"],["Latest batch escape",pct(metric?.batch.escape_rate)],
        ["Team return",num(metric?.batch.team_return)],["Ticks per second",num(metric?.steps_per_second)]])}</dl>
        <p class="muted">Recent checkpoints ${esc(rows.slice(-run.training.keep).map(row=>row.checkpoint).join(" · ")||"Pending")}</p></div>
        <div class="cards">${[
          [r=>r.batch.escape_rate,"Training batch escape"],[r=>r.batch.team_return,"Team return"],
          [r=>r.policy_loss,"Policy loss"],[r=>r.value_loss,"Value loss"],[r=>r.entropy,"Entropy"],
          [r=>r.steps_per_second,"Throughput"],
        ].map(([field,title])=>series(rows,field,title)).join("")}</div>`;
    }catch(ex){if(version===routeVersion)error(ex.message);}
  }
  selection.onchange=read;
  await read();
  if(version===routeVersion)labTimer=setInterval(read,3500);
}
async function evolution(version){
  if(!index.replays?.length){$("other").textContent="No recordings are available to compare.";return;}
  $("other").innerHTML=`<div class="compare">${[0,1].map(i=>`<div class="panel data">
    <label>Recording ${i+1} <select id="compare-${i}">${options(index.replays)}</select></label>
    <canvas id="view-${i}" width="650" height="650"></canvas><div id="meta-${i}"></div></div>`).join("")}</div>
    <div class="controls"><button id="compare-play">Play / pause</button><label for="compare-tick">Shared tick</label>
    <input type="range" min="0" value="0" id="compare-tick"><output id="compare-out"></output></div>`;
  $("compare-1").selectedIndex=Math.max(0,index.replays.findIndex(p=>p.includes("navigation-learned")));
  const sides=[];
  let tick=0;
  const slider=$("compare-tick");
  const redraw=()=>{
    slider.max=Math.max(1,...sides.filter(Boolean).map(r=>r.frames.length));
    slider.value=tick;
    $("compare-out").value=stamp(Math.floor(tick));
    sides.forEach((data,i)=>render($(`view-${i}`),data,Math.min(tick,data.frames.length),{trails:true}));
  };
  async function side(i){
    const select=$(`compare-${i}`),path=select.value;
    try{
      const data=await recording(path);
      if(version!==routeVersion||select.value!==path)return;
      sides[i]=data;
      $(`meta-${i}`).textContent=`${data.policies.runner} · ${data.outcome.escaped}/${data.rules.runners} escaped · seed ${data.seed}`;
      redraw();
    }catch(ex){if(version===routeVersion)error(ex.message);}
  }
  await Promise.all([0,1].map(i=>{const s=$(`compare-${i}`);s.onchange=()=>side(i);return side(i);}));
  if(version!==routeVersion)return;
  compareClock={playing:false,update(dt){tick=advance(tick,dt,1,+slider.max);redraw();if(tick>=+slider.max)this.playing=false;}};
  slider.oninput=()=>{compareClock.playing=false;tick=+slider.value;redraw();};
  $("compare-play").onclick=()=>{if(tick>=+slider.max)tick=0;compareClock.playing=!compareClock.playing;};
}
function outcomeDetail(report){
  const s=report.summary;
  const runner=report.labels?.runner||(report.checkpoint&&report.checkpoint!=="None"?report.checkpoint:"Runner");
  const admin=report.labels?.admin||(report.admin_checkpoint&&report.admin_checkpoint!=="None"?report.admin_checkpoint:report.admin);
  return `<h3>${esc(runner)} vs ${esc(admin)}</h3>
  <dl class="cardstats">${stats([["Episodes",s.episodes],["Escape",pct(s.escape_rate)],["95% Wilson",s.wilson95.map(pct).join(" – ")],
     ["Escaped fraction",pct(s.escaped_fraction)],["Puzzle",pct(s.puzzle_rate)],["Mean success ticks",num(s.success_ticks)],
     ["Mean edits",num(s.mean_edits)],["Mean cost",num(s.mean_cost)],["Coverage",pct(s.coverage)],
     ...(s.survival==null?[]:[["Survived",pct(s.survival)]])])}</dl>
  <p class="muted">${esc(report.split)} seeds ${report.episodes[0]?.seed}–${report.episodes.at(-1)?.seed}
  · ${report.settings?.greedy===false?"sampled actions":"deterministic policy"} · memory ${report.settings?.memory===false?"reset each tick":"normal"} · communication ${esc(report.settings?.communication??report.communication??"normal")}</p>
  ${(report.replays??[]).map(p=>`<button data-recording="${esc(p.replaceAll("\\","/"))}">Open ${esc(label(p))}</button>`).join(" ")}`;
}
async function tournament(version){
  if(!index.tournaments?.length){$("other").textContent="No tournament evaluations yet.";return;}
  $("other").innerHTML=`<label>Tournament <select id="matches">${options(index.tournaments,p=>p.split("/").at(-1))}</select></label><div id="matrix"></div><div class="panel data" id="match">Select an evaluated matchup.</div>`;
  const selection=$("matches");
  async function read(){
    const path=selection.value;
    try{
      const data=await json("/"+file(path));
      if(version!==routeVersion||path!==selection.value)return;
      const cells=new Map(data.cells.map(c=>[`${c.row}-${c.column}`,c]));
      $("matrix").innerHTML=`<div class="table-scroll"><table><thead><tr><th>Runner / Administrator</th>
      ${data.administrators.map(a=>`<th>${esc(a)}</th>`).join("")}</tr></thead><tbody>
      ${data.runners.map((r,i)=>`<tr><th>${esc(r)}</th>${data.administrators.map((_,j)=>{
        const key=`${i}-${j}`,c=cells.get(key);
        return c?`<td><button data-match="${key}" style="background:rgba(122,173,107,${.08+.45*c.summary.escape_rate})">${pct(c.summary.escape_rate)} · n=${c.summary.episodes}</button></td>`:"<td>Unavailable</td>";
      }).join("")}</tr>`).join("")}</tbody></table></div>`;
      $("matrix").onclick=e=>{const cell=cells.get(e.target.closest("[data-match]")?.dataset.match);if(cell)$("match").innerHTML=outcomeDetail(cell);};
    }catch(ex){if(version===routeVersion)error(ex.message);}
  }
  selection.onchange=read;
  await read();
}
async function observatory(version){
  $("other").innerHTML=`<div class="cards"><div class="panel data"><h2>Exploration</h2>
    <label>Recording <select id="heat-select">${options(index.replays??[])}</select></label>
    <canvas id="heat" width="650" height="650" class="chart"></canvas><p class="muted">Cell occupancy accumulated across active Runners in this recorded episode.</p><div id="behavior"></div>
    </div><div class="panel data"><h2>Evaluation</h2><label>Report <select id="report-select">${options(index.evaluations??[],p=>p.split("/").at(-1))}</select></label><div id="results">No standalone evaluation reports.</div></div></div>`;
  const select=$("heat-select"), reports=$("report-select");
  async function heat(){
    if(!select.value)return;
    const data=await recording(select.value);
    if(version!==routeVersion)return;
    const visits=new Map();
    for(const frame of [data.initial,...data.frames.map(f=>f.state)])frame.positions.forEach((p,i)=>{
      if(!frame.escaped[i]&&!frame.eliminated?.[i])visits.set(p.join(","),(visits.get(p.join(","))??0)+1);
    });
    render($("heat"),data,data.frames.length,{heat:visits});
    $("behavior").innerHTML=`<dl class="cardstats">${stats([
      ["Cells occupied",visits.size],["Edits",data.outcome.edits],
      ["Plate participants",data.outcome.individual.flatMap((r,i)=>r.plate_participation?[NAMES[i]]:[]).join(", ")||"None"],
      ["Signal counts",Object.entries(data.outcome.signal_counts).map(([k,v])=>`${k} × ${v}`).join(", ")||"Disabled"],
    ])}</dl>`;
  }
  async function report(){
    if(!reports.value)return;
    const data=await json("/"+file(reports.value));
    if(version===routeVersion)$("results").innerHTML=outcomeDetail(data);
  }
  select.onchange=()=>heat().catch(e=>error(e.message));reports.onchange=()=>report().catch(e=>error(e.message));
  await Promise.all([heat(),report()]);
}
async function route(){
  const version=++routeVersion;
  clearInterval(labTimer);compareClock=null;
  const hash=location.hash.slice(1);
  page=titles[hash]?hash:"arena";
  playing=false;transport();
  $("title").textContent=titles[page];
  $("arena").hidden=page!=="arena";$("arena-tools").hidden=page!=="arena";$("other").hidden=page==="arena";
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("active",a.hash===`#${page}`));
  error("");
  try{
    if(page==="arena"){last=-1;paint();}
    else{
      $("other").textContent="Loading artifacts…";
      await inventory();
      if(version===routeVersion)await ({lab,evolution,tournament,observatory}[page])(version);
    }
  }catch(ex){if(version===routeVersion)error(ex.message);}
}
function cinema(){
  if(document.body.classList.contains("cinema")){
    document.body.classList.remove("cinema");
    if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});
  }else{
    document.body.classList.add("cinema");
    document.documentElement.requestFullscreen?.().catch(()=>{});
  }
}
$("replays").onchange=()=>load($("replays").value);
$("agents").onclick=e=>{
  const button=e.target.closest("[data-agent]");
  if(!button)return;
  selected=+button.dataset.agent;
  $("agents").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b===button));
  last=-1;paint();
};
$("play").onclick=toggle;
$("restart").onclick=()=>{playing=false;transport();seek(0);};
$("step").onclick=()=>{playing=false;transport();seek(Math.floor(cursor)+1);};
$("scrub").oninput=()=>{playing=false;transport();seek(+$("scrub").value);};
$("vision").onchange=$("trails").onchange=$("speech").onchange=paint;
$("cognition-mode").onchange=paint;
$("shot-mode").onchange=paint;
$("cinema").onclick=cinema;
$("camera").onclick=()=>{
  const active=$("camera").getAttribute("aria-pressed")!=="true";
  $("camera").setAttribute("aria-pressed",active);
  $("camera").textContent=active?"Overhead":"Follow";
  if(active&&selected<0)$("agents").querySelector('[data-agent="0"]')?.click();
  paint();
};
$("export").onclick=()=>{
  if(!replay)return;
  const a=document.createElement("a");
  a.download=`maze-${replay.seed}-${Math.floor(cursor)}.png`;
  a.href=$("maze").toDataURL("image/png");a.click();
};
document.addEventListener("fullscreenchange",()=>{if(!document.fullscreenElement)document.body.classList.remove("cinema");});
document.addEventListener("click",e=>{
  const jump=e.target.closest("[data-jump]");
  if(jump){playing=false;transport();seek(+jump.dataset.jump);}
  const r=e.target.closest("[data-recording]");
  if(r){
    const path=r.dataset.recording;
    if([...$("replays").options].some(o=>o.value===path))$("replays").value=path;
    location.hash="arena";load(path);
  }
});
document.addEventListener("keydown",e=>{
  if(page!=="arena"||e.target.matches("input,button,select"))return;
  if(e.code==="Space"){e.preventDefault();toggle();}
  if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();seek(Math.floor(cursor)+(e.key==="ArrowRight"?1:-1));}
  if(e.key==="Escape"&&document.body.classList.contains("cinema"))cinema();
  if(e.key.toLowerCase()==="f")cinema();
});
window.addEventListener("hashchange",route);
try{
  await inventory();
  const list=index.replays??[];
  $("replays").innerHTML=options(list);
  const parameters=new URLSearchParams(location.search);
  const requested=parameters.get("replay");
  const first=(requested&&list.find(p=>p.split("/").at(-2)===requested||p.endsWith("/"+requested)))
    || list.find(p=>p.includes("/showcase/")&&p.includes("escape"))
    || list.find(p=>p.includes("/balance/2-2/")&&p.includes("escape")) || list[0];
  await route();
  if(first){
    $("replays").value=first;
    await load(first);
    const camera=parameters.get("shot");
    if(["wide","track","director"].includes(camera))$("shot-mode").value=camera;
    const tick=Number(parameters.get("at"));
    seek(Number.isFinite(tick)?tick:0);
  }
  else $("empty").textContent="No recordings found. Generate an evaluation replay to begin.";
}catch(ex){error(ex.message);$("empty").textContent="The artifact index could not be loaded.";}
requestAnimationFrame(animation);


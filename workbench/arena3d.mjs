import {COLORS,NAMES,at,eventText,verify} from "./replay.mjs";
import {Conversation,verdict} from "./arena-social.mjs";

const $=id=>document.getElementById(id);
const query=new URLSearchParams(location.search);
const primaryKinds=new Set(["key_discovered","key_acquired","exit_discovered","exit_unlocked","key_drop",
  "gates_closed","gates_open","detect","search","shift","hit","eliminated","patrol_hit","runner_eliminated","replan",
  "escape","team_escape","team_defeat","timeout","artifact","puzzle","night",
  "hold","climb","climb_landed","sprint","warning","key_transfer"]);
let index,v5,replay,view,conversation,cursor=0,playing=false,selected=Number(query.get("runner"))||0,last=0,events=[];
let reveal=query.get("reveal")==="director";
let sceneClass,quality=["low","medium","high","flat"].includes(query.get("quality"))?query.get("quality"):"medium";
let fps={start:0,count:0};
let initial=true;
const ui=$("arena");

function say(e){
  const name=NAMES[e.runner]??"Runner";
  switch(e.kind){
    case "key_discovered": return name+" discovered the access key";
    case "key_acquired": return name+" took the access key";
    case "key_drop": return name+" dropped the key";
    case "exit_discovered": return name+" discovered the secret exit";
    case "exit_unlocked": return name+" unlocked the exit";
    case "gates_closed": return "Glade gates closed · "+e.outside.length+" outside";
    case "gates_open": return "Dawn · Glade gates opened";
    case "detect": return "Creature "+(e.creature+1)+" detected "+name;
    case "search": return "Creature "+(e.creature+1)+" lost sight";
    case "hit": return name+" was hit";
    case "eliminated": return name+" was eliminated";
    case "shift": return "Administrator reconfigured two corridors";
    case "hold": return name+" restrained creature "+(e.creature+1);
    case "climb": return name+" started climbing a vine wall";
    case "climb_landed": return name+" landed beyond the wall";
    case "sprint": return name+" sprinted";
    case "warning": return name+" sensed possible danger";
    case "key_transfer": return name+" passed the key to "+NAMES[e.receiver];
    case "team_escape": return replay.rules.mode==="hidden"?"All loyal Runners escaped":eventText(e);
    default:return eventText(e);
  }
}
function options(node,values){
  node.replaceChildren(...Object.entries(values).map(([value,label])=>new Option(label,value)));
}
function notice(value){
  $("notice").hidden=!value;$("notice").textContent=value??"";
}
function check(data){
  if(data?.schema===1)return verify(data);
  if(![4,5].includes(data?.schema)||data.source!=="simulation"||!Array.isArray(data.frames)||!data.frames.length||
     !Array.isArray(data.events)||data.board?.length!==data.rules?.size||!data.layout?.gates||
     !data.initial?.positions||!data.outcome)throw new Error("This file is missing V4 replay data.");
  return data;
}
async function response(url,opts){
  const r=await fetch(url,opts);
  if(!r.ok){
    let message;
    if(r.headers.get("content-type")?.includes("json")) message=(await r.json()).error;
    throw new Error(message||"Could not load data ("+r.status+")");
  }
  return r.json();
}

class FlatView{
  constructor(container,replay){
    this.container=container;this.replay=replay;
    this.canvas=document.createElement("canvas");
    this.c=this.canvas.getContext("2d");container.replaceChildren(this.canvas);
  }
  draw(t){
    const {canvas,c,replay:r}=this;
    const w=this.container.clientWidth,h=this.container.clientHeight;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    const s=at(r,t), n=r.rules.size,cell=Math.min(w,h)*.85/n, x0=(w-cell*n)/2,y0=(h-cell*n)/2;
    c.fillStyle=s.night?"#202a34":"#546350";c.fillRect(0,0,w,h);
    const board=r.board.map(row=>row.slice());
    for(const e of r.events)if(e.kind==="shift"&&e.tick<=t){
      board[e.opened[0]][e.opened[1]]=1;board[e.closed[0]][e.closed[1]]=0;
    }
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const z=r.layout?.zones[y][x];
      if(z===255)continue;
      c.fillStyle=z===0||!r.layout&&board[y][x]===2?"#899963":board[y][x]?"#596251":"#959584";
      c.fillRect(x0+x*cell,y0+y*cell,cell-.7,cell-.7);
    }
    function dot(p,color,radius=.26){
      if(!p)return;
      c.fillStyle=color;c.beginPath();c.arc(x0+(p[1]+.5)*cell,y0+(p[0]+.5)*cell,radius*cell,0,Math.PI*2);c.fill();
    }
    for(const [a,b] of r.layout?.gates??[]){
      const q=[(a[0]+b[0])/2,(a[1]+b[1])/2];
      if(s.gates)dot(q,"#e1bd82",.29);
    }
    dot(r.layout?.exit??r.exit,s.open?"#b1d7a8":"#4a3e38");
    dot(s.key,"#acd0bd");
    for(const b of s.creatures??(s.patrols??[]).map(pos=>({pos})))dot(b.pos,"#25272a",.38);
    s.positions.forEach((p,i)=>{if(!s.escaped[i]&&(s.health?.[i]??1)>0)dot(p,COLORS[i],.34);});
    this.anchors=s.positions.map(([y,x])=>({x:(x0+(x+.5)*cell)/w*100,y:(y0+(y+.5)*cell)/h*100}));
  }
  speechAnchor(i){return this.anchors?.[i];}
  dispose(){this.container.replaceChildren();}
}

async function makeView(){
  view?.dispose();view=null;
  if(quality==="flat"){
    view=new FlatView($("viewport"),replay);
    notice("2D map view");
    return;
  }
  try{
    sceneClass??=(await import("./arena-scene.mjs")).Scene;
    view=new sceneClass($("viewport"),replay,quality);
    notice("");
  }catch(error){
    console.warn("3D renderer unavailable",error);
    view=new FlatView($("viewport"),replay);
    notice("WebGL 2 is unavailable. The replay is open in 2D map view.");
  }
}
function selectCrew(i){
  selected=i;
  for(const [j,button] of [...$("crew").children].entries())button.setAttribute("aria-pressed",String(i===j));
  update();
}
function renderCrew(){
  $("crew").replaceChildren(...replay.initial.positions.map((_,i)=>{
    const button=document.createElement("button");button.type="button";
    const marker=document.createElement("i");
    const character=replay.characters?.[i];
    marker.style.setProperty("--runner",character?.color??COLORS[i]);button.append(marker,document.createTextNode(character?.name??NAMES[i]));
    if(character){
      const cap=document.createElement("small");cap.textContent=character.capability;button.append(cap);
    }
    button.onclick=()=>{selectCrew(i);$("camera").value="follow";};
    return button;
  }));
  selectCrew(Math.min(replay.initial.positions.length-1,selected));
}
function renderEvents(){
  events=replay.events.filter(e=>primaryKinds.has(e.kind));
  $("events").replaceChildren(...events.map(e=>{
    const li=document.createElement("li"),button=document.createElement("button");
    const time=document.createElement("time"),label=document.createElement("span");
    time.textContent=String(e.tick).padStart(3,"0");label.textContent=say(e);
    button.append(time,label);li.append(button);
    button.onclick=()=>{
      if(e.runner!==undefined)selectCrew(e.runner);
      $("camera").value=e.kind==="shift"?"admin":e.kind.startsWith("gates_")?"glade":"director";
      scrub(e.tick,true);
    };
    return li;
  }));
}
async function load(data,label){
  replay=check(data);
  playing=false;cursor=0;fps={start:0,count:0};last=0;
  $("recording").textContent=label;
  $("seed").textContent="SEED "+replay.seed+"  ·  "+replay.rules.size+"×"+replay.rules.size;
  $("policy").textContent=replay.policies.runner+"  /  "+replay.policies.admin;
  $("timeline").max=replay.frames.length;
  conversation=new Conversation(replay);
  $("conversation").hidden=replay.schema!==5;
  $("mystery").hidden=replay.spectator?.saboteur==null;
  renderCrew();renderEvents();
  await makeView();
  if(initial){
    const modes=["aerial","follow","first","glade","director","admin"];
    if(modes.includes(query.get("camera")))$("camera").value=query.get("camera");
    scrub(Number(query.get("at"))||0,true);
  }
  initial=false;
  update();
}
function scrub(t,pause){
  if(!replay)return;
  if(pause)playing=false;
  cursor=Math.min(replay.frames.length,Math.max(0,t));update();
}
function toggle(){
  if(!replay)return;
  if(cursor>=replay.frames.length)cursor=0;
  playing=!playing;update();
}
function update(){
  if(!replay)return;
  const tick=Math.floor(cursor),s=at(replay,tick),r=replay.rules;
  const legacy=replay.schema===1,light=legacy?r.ticks-(r.night_ticks??0):r.daylight;
  $("play").textContent=playing?"Ⅱ":"▶";
  $("play").setAttribute("aria-label",playing?"Pause replay":"Play replay");
  $("day").textContent="Day "+Math.min(r.days,1+Math.floor(tick/r.ticks));
  $("phase-icon").textContent=s.night?"☾":"☼";
  $("clock").textContent=s.night?(r.ticks-tick%r.ticks)+" ticks to dawn":Math.max(0,light-tick%r.ticks)+" ticks to nightfall";
  $("tick").textContent=tick+" / "+replay.frames.length;
  $("timeline").value=tick;
  $("alive").textContent=s.health?s.health.filter(h=>h>0).length:s.positions.length;
  $("escaped").textContent=s.escaped.filter(Boolean).length+" / "+s.positions.length;
  $("key-label").textContent=legacy?"Relics":"Access key";
  $("key").textContent=legacy?(r.artifacts-s.artifacts.length)+" / "+r.artifacts:
    s.open?"Used":s.carrier!==null?NAMES[s.carrier]+" carries it":
    events.some(e=>e.kind==="key_discovered"&&e.tick<=tick)?"Located":"Undiscovered";
  $("exit").textContent=s.open?"Open":"Locked";
  $("food-row").hidden=legacy||s.food===null;$("food").textContent=s.food;
  $("budget-row").hidden=$("camera").value!=="admin";$("budget").textContent=s.budget;
  if(s.climbs_left){
    const climber=replay.characters.findIndex(c=>c.capability==="climber");
    if(climber>=0){
      $("crew").children[climber].querySelector("small").textContent="Climber · "+s.climbs_left[climber]
        +(s.night?" left tonight":" left today");
    }
  }
  const latest=events.findLast(e=>e.tick<=tick);
  const event=latest?.kind==="sprint"
    ? events.findLast(e=>e.tick===latest.tick&&["hold","climb","climb_landed","warning","key_transfer"].includes(e.kind))??latest
    : latest;
  $("caption").hidden=!event||tick-event.tick>7;
  $("caption").textContent=event?say(event):"";
  $("mystery").textContent=reveal?"Director":"Mystery";
  $("mystery").setAttribute("aria-pressed",String(reveal));
  verdict(replay,tick,reveal);
  conversation?.updateLog(tick,selected,localVoice(),(time,runner)=>{selectCrew(runner);scrub(time,true);});
  for(const [i,li] of [...$("events").children].entries()){
    const row=li.firstChild,active=events[i]===event;
    if(active&&row.getAttribute("aria-current")!=="true")
      row.scrollIntoView({block:"nearest",container:"nearest"});
    row.setAttribute("aria-current",String(active));
  }
  $("controls-hint").textContent=$("camera").value==="aerial"?"Drag to orbit · Scroll to zoom":
    $("camera").value==="first"?"First-person spectator camera":"Select an event to jump to its tick";
}
function localVoice(){return $("local-voice").checked||$("camera").value==="first";}
function loop(time){
  requestAnimationFrame(loop);
  if(!replay||!view)return;
  const diff=last?Math.min(100,time-last):0;
  last=time;
  if(playing){
    const before=Math.floor(cursor);
    cursor=Math.min(replay.frames.length,cursor+diff*.007*Number($("speed").value));
    if(cursor===replay.frames.length)playing=false;
    if(before!==Math.floor(cursor))update();
  }
  view.draw(cursor,$("camera").value,selected,$("cutaway").getAttribute("aria-pressed")==="true",time);
  conversation?.draw(cursor,view,selected,localVoice(),$("camera").value);
  if(!fps.start)fps.start=time;
  fps.count++;
  if(time-fps.start>=1800){
    const value=Math.round(fps.count*1000/(time-fps.start));
    $("performance").textContent=value+" FPS";
    fps={start:time,count:0};
  }
}
function labelFor(path){
  const titles={expedition:"Expedition 8104",crossing:"Blocked route",escape:"Reference escape",learned:"Learned navigation",survival:"Learned survival escape","large-navigation":"Learned 31 × 31 escape",
    field:"V5 · Five specialists",hidden:"V5 · Hidden role (scripted)","team-learned":"V5 · Learned specialists","hidden-learned":"V5 · Learned Saboteur",
    "formal-exposure":"V5 · Exposure (random-ballot control)","expedition-31":"V5 · Full maze expedition",
    conversation:"V5 · Acknowledged report",scout:"V5 · Scout's discovery",guardian:"V5 · Guardian restraint",
    climber:"V5 · Climber crossing",sprinter:"V5 · Sprint before dusk",sentinel:"V5 · Sentinel warning"};
  const file=path.split("/").at(-1).replace(".json","");
  return path.includes("/v4/")||path.includes("/v5/")?(titles[file]??file):"Legacy · "+path.split("/").slice(-2).join(" / ").replace(".json","");
}
async function loadPath(path){
  try{await load(await response("/"+path),labelFor(path));}
  catch(error){notice(error.message);}
}
$("play").onclick=toggle;
$("restart").onclick=()=>scrub(0,true);
$("step").onclick=()=>scrub(Math.floor(cursor)+1,true);
$("timeline").oninput=e=>scrub(Number(e.target.value),true);
$("camera").onchange=update;
$("local-voice").onchange=update;
$("conversation").ontoggle=update;
$("mystery").onclick=()=>{reveal=!reveal;update();};
$("cutaway").onclick=e=>e.target.setAttribute("aria-pressed",String(e.target.getAttribute("aria-pressed")==="false"));
$("full").onclick=async()=>{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await ui.requestFullscreen();
};
$("library").onchange=e=>loadPath(e.target.value);
$("dismiss").onclick=()=>$("match").close();
function matchupOptions(){
  const mode=$("mode").value, legacy=mode==="v4", hidden=mode==="hidden";
  options($("runner"),legacy?index.runners:v5?.runners??{});
  if(legacy&&index.runners.survival)$("runner").value="survival";
  if(!legacy&&v5?.runners?.learned)$("runner").value="learned";
  $("population").disabled=legacy||mode==="classic"||hidden;
  if(mode==="classic")$("population").value="4";
  if(hidden)$("population").value="5";
  $("population-row").hidden=legacy;
  $("saboteur-row").hidden=!hidden;$("reveal-row").hidden=!hidden;
  $("voice-row").hidden=legacy;$("abilities-row").hidden=legacy||mode==="classic";
  $("start").disabled=!(legacy?index?.matches:v5?.matches);
}
$("mode").onchange=matchupOptions;
$("setup").onclick=async()=>{
  try{
    index=await response("/api/v4");
    v5=await response("/api/v5").catch(()=>v5);
    options($("admin"),index.admins);options($("saboteur"),v5?.saboteurs??{});
    $("admin").value="random";
  }catch{
    // Static builds can still change the display preset and play all recordings.
  }
  $("quality").value=quality;
  matchupOptions();
  $("match-status").textContent=index?.matches?"The simulator runs the match, then opens its recording in the arena.":
    "For new matches, serve the Arena with python -m maze workbench.";
  $("match").showModal();
};
$("quality").onchange=async e=>{
  quality=e.target.value;
  if(replay)await makeView();
};
$("matchup").onsubmit=async e=>{
  e.preventDefault();
  const f=new FormData(e.target);
  const mode=f.get("mode");
  const opts={runner:f.get("runner"),admin:f.get("admin"),size:Number(f.get("size")),
              difficulty:f.get("difficulty"),seed:Number(f.get("seed")),schedule:f.get("schedule"),
              food:f.has("food"),gates:f.has("gates")};
  if(mode!=="v4")Object.assign(opts,{mode,population:Number($("population").value),saboteur:$("saboteur").value,
    communication:f.has("communication"),capabilities:f.has("capabilities")});
  $("start").disabled=true;
  $("match-status").textContent="Simulating autonomous match…";
  try{
    const data=await response(mode==="v4"?"/api/v4/matches":"/api/v5/matches",
      {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(opts)});
    const id="generated-"+Date.now();
    for(const existing of [...$("library").options])if(existing.value.startsWith("generated-"))existing.remove();
    const label="New match · "+opts.seed;
    $("library").prepend(new Option(label,id));
    $("library").value=id;
    $("library").onchange=event=>event.target.value===id?load(data,label):loadPath(event.target.value);
    reveal=$("reveal").value==="director"&&mode==="hidden";
    await load(data,label);
    $("match").close();toggle();
  }catch(error){$("match-status").textContent=error.message;}
  finally{$("start").disabled=false;}
};
document.addEventListener("keydown",e=>{
  if(e.target.matches("button,select,input")||$("match").open)return;
  if(e.code==="Space"){e.preventDefault();toggle();}
  if(e.key==="ArrowLeft"||e.key==="ArrowRight")scrub(Math.floor(cursor)+(e.key==="ArrowRight"?1:-1),true);
});
try{
  index=await response("/api/v4").catch(()=>response("/v4-manifest.json"));
  v5=await response("/api/v5").catch(()=>response("/v5-manifest.json")).catch(()=>null);
  options($("runner"),index.runners);options($("admin"),index.admins);
  if(index.runners.trained)$("runner").value="trained";
  const catalog=[...(v5?.recordings??[]),...index.recordings,...index.legacy];
  options($("library"),Object.fromEntries(catalog.map(path=>[path,labelFor(path)])));
  const path=catalog.find(path=>path.endsWith("/"+query.get("replay"))||path===query.get("replay"))
    ??catalog.find(path=>path.endsWith("/team-learned.json"))??catalog.find(path=>path.endsWith("/field.json"))
    ??catalog.find(path=>path.endsWith("/expedition.json"))??catalog[0];
  if(path){$("library").value=path;await loadPath(path);}
  else notice("No recordings are available. Start a new match.");
}catch(error){notice(error.message);}
requestAnimationFrame(loop);

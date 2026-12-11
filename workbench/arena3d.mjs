import {COLORS,NAMES,at,eventText,verify} from "./replay.mjs";
import {Conversation,verdict} from "./arena-social.mjs";
import {Debrief,nextReport} from "./expedition-debrief.mjs";

const $=id=>document.getElementById(id);
const query=new URLSearchParams(location.search);
const primaryKinds=new Set(["key_discovered","key_acquired","exit_discovered","exit_unlocked","key_drop",
  "gates_closed","gates_open","detect","search","shift","hit","eliminated","patrol_hit","runner_eliminated","replan",
  "escape","team_escape","team_defeat","timeout","artifact","puzzle","night",
  "hold","climb","climb_landed","sprint","warning","key_transfer","plant","tend","harvest","crop_ready",
  "eat","sleep","wake","rest","exhausted","starved","recovered","give_food","return_before_dusk","box_food",
  "request_key","key_refused","key_withheld","key_flagged","exposure","pursuit_burst",
  "shift_warning","shift_cancelled","task_complete","board_publish","board_read"]);
const survivalActions=new Set(["plant","tend","harvest","eat","sleep","wake","rest","give_food","return_before_dusk"]);
let index,v5,v52,replay,view,conversation,cursor=0,playing=false,selected=Number(query.get("runner"))||0,last=0,events=[];
const roleModes=["marked","mystery","director"];
let roleMode=roleModes.includes(query.get("reveal"))?query.get("reveal"):"marked";
let roleVisible=true;
const survivalSchema=replay=>[52,57,58,581,59,591].includes(replay.schema);
const bornRunner=id=>id.startsWith("born-");
const expeditionRunner=id=>id.startsWith("expedition-")||bornRunner(id);
const longGameRunner=id=>["d0","d1","d2","d3","e0","e1","e2","e3","e4","e5","e6","e7"].includes(id);
const strategyRunner=id=>["macro57","bounded57","control57"].includes(id)||longGameRunner(id)||expeditionRunner(id);
let sceneClass,quality=["low","medium","high","flat"].includes(query.get("quality"))?query.get("quality"):"medium";
let fps={start:0,count:0};
let initial=true;
const ui=$("arena");
const debrief=new Debrief($("daily-report"),{
  open:()=>{playing=false;update();},
  close:resume=>{if(resume&&cursor<replay.frames.length){playing=true;update();}},
  jump:(tick,who)=>{if(who!=null){selectCrew(who);$("camera").value="follow";}else $("camera").value="admin";scrub(tick,true);}
});
$("daily-debrief").onclick=()=>{
  debrief.limit=Math.max(debrief.limit??0,Math.floor(cursor));
  debrief.show(debrief.current??Math.floor(cursor),playing);
};
if(["dawn","sunset","both","off"].includes(query.get("debrief")))$("daily-mode").value=query.get("debrief");
const TASK_NAMES={rendezvous:"Rendezvous",expedition:"Group exploration",escort:"Escort",
  resource:"Supply run",food:"Food delivery",evacuate:"Evacuation"};
const CAPABILITY_ICONS={
  sprinter:["ϟ","Sprinter"],scout:["⌕","Scout"],guardian:["⛨","Guardian"],
  climber:["↟","Climber"],sentinel:["◈","Sentinel"],ordinary:["•","Runner"]
};
let runnerBadges=[];

function badgeFor(i){
  const cap=replay.characters?.[i]?.capability??"ordinary";
  const isSaboteur=roleVisible&&i===replay.spectator?.saboteur;
  const role=replay.spectator?.role??"Saboteur";
  const [icon,label]=CAPABILITY_ICONS[cap]??CAPABILITY_ICONS.ordinary;
  return {icon:isSaboteur?"!":icon,label:isSaboteur?role+" · "+label:label,cap,isSaboteur};
}

function renderRunnerBadges(){
  runnerBadges=replay.initial.positions.map((_,i)=>{
    const badge=document.createElement("span");
    const {icon,label,cap,isSaboteur}=badgeFor(i);
    badge.className="runner-badge";
    badge.dataset.runner=String(i);
    badge.dataset.capability=cap;
    if(isSaboteur)badge.dataset.role="saboteur";
    badge.style.setProperty("--runner",replay.characters?.[i]?.color??COLORS[i]);
    badge.title=label;
    badge.textContent=icon;
    badge.hidden=true;
    return badge;
  });
  // Reserve the real head position for the role badge when runners cluster.
  runnerBadges.sort((a,b)=>Boolean(b.dataset.role)-Boolean(a.dataset.role));
  $("runner-badges").replaceChildren(...runnerBadges);
}

function drawRunnerBadges(camera){
  const {clientWidth:w,clientHeight:h}=ui;
  const filled=[];
  for(const badge of runnerBadges){
    const i=Number(badge.dataset.runner);
    const anchor=camera==="first"&&i===selected?null:view.speechAnchor?.(i);
    badge.hidden=!anchor;
    if(!anchor)continue;
    const x=Math.min(w-11,Math.max(11,w*anchor.x/100));
    const y=Math.min(h-4,Math.max(20,h*anchor.y/100));
    const center=[0,-22,22,-44,44].map(dx=>x+dx).find(p=>p>=11&&p<=w-11&&
      !filled.some(q=>Math.abs(q.x-p)<20&&Math.abs(q.y-y)<20))??x;
    filled.push({x:center,y});
    badge.style.left=center+"px";
    badge.style.top=y+"px";
  }
}

function say(e){
  const name=NAMES[e.runner]??"Runner";
  switch(e.kind){
    case "key_discovered": return name+" discovered "+(e.key_id===undefined?"the access key":"key "+(e.key_id+1));
    case "key_acquired": return name+" took "+(e.key_id===undefined?"the access key":"key "+(e.key_id+1));
    case "key_drop": return name+" dropped "+(e.key_id===undefined?"the key":"key "+(e.key_id+1))+
      (e.cause==="custody expired"?" · custody expired":"");
    case "exit_discovered": return name+" discovered the secret exit";
    case "exit_unlocked": return name+" unlocked the exit"+(e.key_id===undefined?"":" with key "+(e.key_id+1));
    case "gates_closed": return "Glade gates closed · "+e.outside.length+" outside";
    case "gates_open": return "Dawn · Glade gates opened";
    case "detect": return "Creature "+(e.creature+1)+" detected "+name;
    case "pursuit_burst": return "Creature "+(e.creature+1)+" closed in on "+name;
    case "search": return "Creature "+(e.creature+1)+" lost sight";
    case "hit": return name+" was hit";
    case "eliminated": return name+" was eliminated";
    case "shift": return "Administrator reconfigured two corridors";
    case "shift_warning": return "Wall movement scheduled · "+e.swaps.length+" swap"+(e.swaps.length===1?"":"s")+" at T"+e.execute;
    case "shift_cancelled": return "Wall movement cancelled after safety check";
    case "task_complete": return (TASK_NAMES[e.task]??"Task")+" · "+name+" completed their part";
    case "hold": return name+" restrained creature "+(e.creature+1);
    case "climb": return name+" started climbing a vine wall";
    case "climb_landed": return name+" landed beyond the wall";
    case "sprint": return name+" sprinted";
    case "warning": return name+" sensed possible danger";
    case "key_transfer": return name+" passed the key to "+NAMES[e.receiver];
    case "request_key": return name+" asked "+NAMES[e.receiver]+" for key "+(e.key_id+1);
    case "key_refused": return name+" refused to hand over key "+(e.key_id+1);
    case "key_withheld": return name+" kept the key after a handoff request";
    case "key_flagged": return name+"'s handoff was flagged by "+e.witnesses.map(i=>NAMES[i]).join(" and ");
    case "exposure": return e.cause?"The Warden was exposed by witnessed key withholding":"The hidden role was exposed at a hearing";
    case "team_escape": return replay.rules.mode==="hidden"?"All loyal Runners escaped":eventText(e);
    case "plant": return name+" planted plot "+(e.plot+1);
    case "tend": return name+" tended plot "+(e.plot+1);
    case "harvest": return name+" harvested "+e.added+" portions for storage";
    case "crop_ready": return "Plot "+(e.plot+1)+" is ready to harvest";
    case "eat": return name+(e.source==="eat_ration"?" ate a carried ration":" ate from storage");
    case "sleep": return name+" went to sleep in the Glade";
    case "wake": return name+" got up";
    case "rest": return name+" stopped to rest";
    case "board_publish": return name+" posted a report at the Glade";
    case "board_read": return name+" read "+(e.records?.length??0)+" board reports";
    case "exhausted": return name+" ran out of energy";
    case "starved": return name+" is too hungry to move";
    case "recovered": return name+" can move again";
    case "give_food": return name+" gave a ration to "+NAMES[e.receiver];
    case "return_before_dusk": return name+" returned to the Glade before dusk";
    case "box_food": return "The Box delivered "+e.added+" portions";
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
  if(![4,5,52,57,58,581,59,591].includes(data?.schema)||data.source!=="simulation"||!Array.isArray(data.frames)||!data.frames.length||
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
    for(const key of s.access_keys??[{cell:s.key}])dot(key.cell,"#acd0bd");
    for(const b of s.creatures??(s.patrols??[]).map(pos=>({pos})))dot(b.pos,"#25272a",.38);
    s.positions.forEach((p,i)=>{if(!s.escaped[i]&&(s.health?.[i]??1)>0)dot(p,COLORS[i],.34);});
    this.anchors=s.positions.map(([y,x],i)=>s.escaped[i]||(s.health?.[i]??1)<=0?null:
      {x:(x0+(x+.5)*cell)/w*100,y:(y0+(y+.5)*cell)/h*100});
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
    const name=character?.name??NAMES[i];
    button.setAttribute("aria-label",name+" · "+badgeFor(i).label);
    marker.style.setProperty("--runner",character?.color??COLORS[i]);button.append(marker,document.createTextNode(name));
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
      $("camera").value=e.kind==="shift"?"admin":e.kind.startsWith("gates_")?"glade":
        ["plant","tend","harvest","crop_ready"].includes(e.kind)?"farm":e.kind==="sleep"?"shelter":"director";
      scrub(e.tick+(survivalSchema(replay)&&survivalActions.has(e.kind)?1:0),true);
    };
    return li;
  }));
}
async function load(data,label){
  replay=check(data);
  $("play").disabled=true;
  playing=false;cursor=0;fps={start:0,count:0};last=0;
  debrief.load(replay);debrief.limit=0;
  $("daily-debrief").hidden=$("daily-mode-label").hidden=!survivalSchema(replay);
  roleVisible=roleMode!=="mystery";
  $("recording").textContent=label;
  $("seed").textContent="SEED "+replay.seed+"  ·  "+replay.rules.size+"×"+replay.rules.size;
  $("policy").textContent=replay.policies.runner+"  /  "+replay.policies.admin+
    (survivalSchema(replay)?"  ·  "+({"balanced":"Balanced economy","legacy":"Legacy economy","activity-based":"Activity-based energy","hunger-only":"Hunger-only"}[replay.rules.economy]??"Survival economy"):"");
  $("timeline").max=replay.frames.length;
  conversation=new Conversation(replay);
  $("conversation").hidden=![5,52,57,58,581,59,591].includes(replay.schema);
  $("plan-inspector").hidden=![58,581,59,591].includes(replay.schema);
  $("plan-inspector").open=initial&&!$("plan-inspector").hidden&&query.get("inspect")==="1";
  $("survival-panel").hidden=!survivalSchema(replay)||!replay.rules.needs;
  $("energy-row").hidden=replay.rules.economy==="hunger-only";
  if(replay.schema===591)$("economy").value=replay.rules.economy;
  $("camera").querySelector('[value="farm"]').hidden=!survivalSchema(replay)||!replay.layout.farm.length;
  $("camera").querySelector('[value="shelter"]').hidden=!survivalSchema(replay);
  if($("camera").selectedOptions[0]?.hidden)$("camera").value="aerial";
  $("mystery").hidden=replay.spectator?.saboteur==null;
  renderCrew();renderRunnerBadges();renderEvents();
  await makeView();
  if(initial){
    const modes=["aerial","follow","first","glade","director","admin","farm","shelter"];
    if(modes.includes(query.get("camera")))$("camera").value=query.get("camera");
    scrub(Number(query.get("at"))||0,true);
  }
  initial=false;
  $("play").disabled=false;
  update();
}
function scrub(t,pause){
  if(!replay)return;
  if(pause)playing=false;
  cursor=Math.min(replay.frames.length,Math.max(0,t));update();
}
function toggle(){
  if(!replay)return;
  if(cursor>=replay.frames.length){cursor=0;debrief.dismissed.clear();debrief.current=null;}
  playing=!playing;update();
}
function update(){
  if(!replay)return;
  const tick=Math.floor(cursor),s=at(replay,tick),r=replay.rules;
  if(survivalSchema(replay)&&r.needs){
    const hungerOnly=r.economy==="hunger-only";
    for(const key of hungerOnly?["satiety"]:["satiety","energy"]){
      const number=Math.round(s[key][selected]);
      $(key).value=number;
      $(key+"-text").textContent=number+"/100";
    }
    const state=s.health[selected]===0?"Eliminated":s.escaped[selected]?"Escaped":s.starved[selected]?(hungerOnly?"Starving · slow movement":"Too hungry"):
      s.exhausted[selected]?"Exhausted":s.activity[selected]==="sleep"?"Sleeping":s.activity[selected]==="rest"?"Resting":"Awake";
    const goal=replay.frames[tick-1]?.goals?.[selected];
    const strategy=replay.frames[tick-1]?.strategy54?.[selected];
    const reason={
      initial:"First choice",arrived:"Arrived",danger:"Danger",blocked:"Blocked",
      "gate-phase":"Gate phase","critical-needs":"Critical needs",
      "new-information":"New information",unavailable:"Goal unavailable",timeout:"Timed out",continue:""
    }[strategy?.reason];
    const decision=strategy?(strategy.decision?" · New choice"+(reason?" ("+reason+")":""):" · Following route"):"";
    const evacuation=replay.frames[tick-1]?.evacuation?.[selected];
    const exitKnowledge=evacuation?(evacuation.route?" · Exit route known":evacuation.known?" · Exit location known":" · Exit unknown"):"";
    const doorAction=evacuation?.tool==="leave_maze"?" · Leave maze":evacuation?.tool==="unlock_exit"?" · Unlock exit":"";
    const tactical=replay.frames[tick-1]?.survival_instinct?.[selected];
    const maneuver=tactical?.tactical?" · Tactical evasion":tactical?.resumed?" · Route resumed":
      tactical?.tool==="pack"?" · Packing ration":"";
    const planning=replay.frames[tick-1]?.strategy?.runners?.[selected];
    const commitment=planning?.plans.find(p=>p.status==="committed");
    const reroute=replay.frames[tick-1]?.strategy?.reroutes?.some(e=>e.runner===selected)?" · Replanned after wall shift":"";
    const coordinated=commitment?" · "+(TASK_NAMES[commitment.kind]??commitment.kind)+" with "+
      NAMES[commitment.initiator===selected?commitment.partner:commitment.initiator]:
      planning?.action==="TASK_PROPOSAL"?" · Proposing "+(TASK_NAMES[planning.task]??planning.task):"";
    const cap=replay.characters?.[selected]?.capability;
    const ability=cap==="guardian"?(s.cooldowns?.[selected]?" · Restraint in "+s.cooldowns[selected]+" ticks":" · Restraint ready"):
      cap==="climber"&&s.climbs_left?" · "+s.climbs_left[selected]+" climb left":"";
    $("activity").textContent=state+" · "+s.health[selected]+" HP · "+s.ration[selected]+" ration"+ability+
      (goal?" · "+goal:"")+decision+exitKnowledge+doorAction+maneuver+coordinated+reroute;
    const sleeping=s.activity.filter(a=>a==="sleep").length;
    const resting=s.activity.filter(a=>a==="rest").length;
    const inside=s.positions.filter(([y,x],i)=>s.health[i]&&!s.escaped[i]&&replay.layout.zones[y][x]===0).length;
    const active=s.health.filter((h,i)=>h&&!s.escaped[i]).length;
    const farmers=new Set(replay.events.filter(e=>["plant","tend","harvest"].includes(e.kind)&&
      e.tick>=tick-1&&e.tick<tick).map(e=>e.runner));
    $("glade-stock").textContent="Storage "+s.food+"/"+r.storage_limit+" · "+
      farmers.size+" farming · "+sleeping+" asleep · "+resting+" resting · "+(active-inside)+" outside";
    $("crop-status").replaceChildren(...s.crops.map((c,j)=>{
      const plot=document.createElement("li");
      plot.textContent=(j+1)+" · "+c.status+(c.status==="growing"?" "+Math.round(c.age/r.growth*100)+"%":"");
      return plot;
    }));
  }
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
  $("key-label").textContent=legacy?"Relics":s.access_keys?"Access keys":"Access key";
  $("key").textContent=legacy?(r.artifacts-s.artifacts.length)+" / "+r.artifacts:
    s.open?"Used":s.access_keys?s.access_keys.map(k=>k.carrier!==null
      ?(k.id+1)+" · "+NAMES[k.carrier]:(k.id+1)+" · Ground").join("  /  "):
    s.carrier!==null?NAMES[s.carrier]+" carries it":
    events.some(e=>e.kind==="key_discovered"&&e.tick<=tick)?"Located":"Undiscovered";
  $("exit").textContent=s.open?"Open":"Locked";
  $("food-row").hidden=legacy||s.food===null;$("food").textContent=s.food;
  $("budget-row").hidden=$("camera").value!=="admin";
  const wallPlan=replay.frames[tick-1]?.strategy?.pending;
  $("budget").textContent=wallPlan?s.budget+" · shift at T"+wallPlan[0]:s.budget;
  if(s.climbs_left){
    const climber=replay.characters.findIndex(c=>c.capability==="climber");
    if(climber>=0){
      $("crew").children[climber].querySelector("small").textContent="Climber · "+s.climbs_left[climber]
        +(s.night?" left tonight":" left today");
    }
  }
  const latest=events.findLast(e=>e.tick<=tick);
  const event=latest?.kind==="sprint"
    ? events.findLast(e=>e.tick===latest.tick&&["hold","climb","climb_landed","warning","key_transfer","plant",
      "tend","harvest","give_food","eat","sleep","exhausted"].includes(e.kind))??latest
    : latest;
  $("caption").hidden=!event||tick-event.tick>7;
  $("caption").textContent=event?say(event):"";
  const showRole=roleMode!=="mystery"||tick>=replay.spectator?.reveal_tick||
    events.some(e=>e.kind==="exposure"&&e.tick<=tick);
  if(showRole!==roleVisible){
    roleVisible=showRole;
    renderRunnerBadges();
    [...$("crew").children].forEach((button,i)=>button.setAttribute("aria-label",
      (replay.characters?.[i]?.name??NAMES[i])+" · "+badgeFor(i).label));
  }
  $("mystery").textContent=roleMode[0].toUpperCase()+roleMode.slice(1);
  $("mystery").setAttribute("aria-pressed",String(roleMode==="director"));
  verdict(replay,tick,roleMode==="director");
  if(!$("plan-inspector").hidden&&$("plan-inspector").open)updatePlanInspector(tick);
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
    const target=Math.min(replay.frames.length,cursor+diff*.0035*Number($("speed").value));
    const stop=survivalSchema(replay)?nextReport(replay,cursor,target,$("daily-mode").value,debrief.dismissed):null;
    cursor=stop??target;
    if(stop!=null){debrief.limit=Math.max(debrief.limit??0,stop);debrief.show(stop,true,true);}
    if(cursor===replay.frames.length)playing=false;
    if(before!==Math.floor(cursor))update();
  }
  view.draw(cursor,$("camera").value,selected,$("cutaway").getAttribute("aria-pressed")==="true",time);
  drawRunnerBadges($("camera").value);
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
  return path.includes("/v591/")?"V5.9.1 · "+file.replaceAll("-"," "):
    path.includes("/v59/")?"V5.9 · "+file.replaceAll("-"," "):
    path.includes("/v581/")?"V5.8.1 · "+file.replaceAll("-"," "):
    path.includes("/v58/")?"V5.8 · "+file.replaceAll("-"," "):
    path.includes("/v57/")?"V5.7 · "+file.replaceAll("-"," "):
    path.includes("/v56/")?"V5.6 · "+file.replaceAll("-"," "):
    path.includes("/v55/")?"V5.5 · "+file.replaceAll("-"," "):
    path.includes("/v54/")?"V5.4 · "+file.replaceAll("-"," "):
    path.includes("/v53/")?"V5.3 · "+file.replaceAll("-"," "):
    path.includes("/v521/")?"V5.2.1 · "+file.replaceAll("-"," "):
    path.includes("/v52/")?"V5.2 · "+file.replaceAll("-"," "):
    path.includes("/v4/")||path.includes("/v5/")?(titles[file]??file):"Legacy · "+path.split("/").slice(-2).join(" / ").replace(".json","");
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
$("plan-inspector").ontoggle=update;

function updatePlanInspector(tick){
  const plan=replay.frames[tick-1]?.strategy?.runners?.[selected]?.value_experiment;
  const name=action=>({independent:"Continue independently",continue:"Continue plan",TASK_PROPOSAL:"Propose",
    TASK_ACCEPT:"Accept",TASK_REJECT:"Decline",TASK_CANCEL:"Cancel",TASK_COMPLETE:"Report completion",
    ROUTE_UPDATE:"Report blocked route",pack:"Pack a ration",eat_store:"Eat at the pantry",
    eat_ration:"Eat carried ration",rest:"Rest",return_home:"Return to the Glade",shorten:"Shorten expedition"})[action]??action;
  const option=replay.expedition?.records[tick-1]?.options?.[selected];
  if(option&&replay.schema===591){
    const pretty=x=>String(x??"").replaceAll("_"," ");
    $("plan-decision").textContent="Goal · "+pretty(option.goal)+"  /  Commitment · "+pretty(option.commitment);
    $("plan-values").textContent="Speech · "+pretty(option.speech)+"  /  Interaction · "+pretty(option.interaction);
    $("admin-values").textContent="Executed · "+pretty(option.executed_tool)+(option.tactical_override?" · C2 tactical override":" · C2 navigation");
    return;
  }
  if(option){
    $("plan-decision").textContent=(option.event+" · "+option.kind+" · "+(option.selected??"")).replaceAll("_"," ");
    $("plan-values").textContent=(option.eta==null?"":("Estimated travel "+option.eta+" ticks · "))+
      (option.logp==null?"":("Policy probability "+(Math.exp(option.logp)*100).toFixed(0)+"% · "))+
      (option.tactical_override?"C2 tactical override":"C2 tactical execution");
    $("admin-values").textContent="";
    return;
  }
  const signed=x=>(x>=0?"+":"")+x.toFixed(2);
  const components=["Survival","Mission","Team benefit","Time and recovery cost","Full-team outcome"];
  const details=values=>values?.map((x,i)=>components[i]+" "+signed(x)).join(" · ");
  const task=plan?.task==="personal"?"Personal preparation":TASK_NAMES[plan?.task];
  const target=plan?.target?" · Target "+plan.target.join(", "):"";
  const eta=plan?.eta!=null?" · ETA "+plan.eta+" ticks":"";
  $("plan-decision").textContent=plan?name(plan.action)+(task?" · "+task:"")+
    " · Independent goal was "+plan.baseline+target+eta+
    (plan.held?" · Carrying a key":"")+(plan.daylight_left!=null?" · Daylight "+plan.daylight_left+" ticks":""):
    "No plan-value decision recorded for this Runner at this tick.";
  $("plan-values").textContent=plan?.value?details(plan.value)+
    (plan.alternative?" · Best other option was "+name(plan.alternative.action)+" ("+details(plan.alternative.value)+")":""):
    "Values are relative to continuing independently.";
  const edit=replay.strategy?.administrator?.findLast(e=>e.tick<tick);
  $("admin-values").textContent=edit?"Administrator at T"+edit.tick+" · Timed "+signed(edit.timed)+
    " · Learned adjustment "+signed(edit.correction)+(edit.swaps?" · "+edit.swaps.length+" swaps":" · No edit"):"";
}
$("mystery").onclick=()=>{roleMode=roleModes[(roleModes.indexOf(roleMode)+1)%roleModes.length];update();};
$("cutaway").onclick=e=>e.target.setAttribute("aria-pressed",String(e.target.getAttribute("aria-pressed")==="false"));
$("full").onclick=async()=>{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await ui.requestFullscreen();
};
$("library").onchange=e=>loadPath(e.target.value);
$("dismiss").onclick=()=>$("match").close();
function matchupOptions(){
  const mode=$("mode").value, legacy=mode==="v4", survival=["survival","warden"].includes(mode),
    hidden=mode==="hidden"||mode==="warden", version=legacy?index:survival?v52:v5;
  const runners={...version?.runners}, wardens={...(survival?v52?.wardens:v5?.saboteurs)};
  const currentRunner=$("runner").value;
  const admins={...(survival?v52?.admins??index.admins:index.admins)};
  if(survival&&$("economy").value==="hunger-only"){
    for(const key of Object.keys(runners))if(!bornRunner(key))delete runners[key];
  }else if(survival){
    delete runners["born-learned"];
    for(const key of Object.keys(runners))if(strategyRunner(key)&&!expeditionRunner(key)&&$("economy").value!=="balanced")delete runners[key];
  }
  if(survival&&$("economy").value==="legacy"){
    delete runners.rebalanced;
    for(const options of [runners,wardens,admins])for(const key of Object.keys(options))
      if(key.startsWith("evolution-"))delete options[key];
  }
  options($("runner"),runners);
  options($("saboteur"),wardens);
  options($("admin"),admins);

  $("saboteur-row").firstChild.textContent=survival?"Warden policy":"Saboteur policy";
  if(legacy&&index.runners.survival)$("runner").value="survival";
  if(!legacy&&version?.runners?.learned)$("runner").value="learned";
  if(survival&&runners.rebalanced)$("runner").value="rebalanced";
  if(runners[currentRunner])$("runner").value=currentRunner;
  if(survival&&$("economy").value==="activity-based"&&!expeditionRunner($("runner").value))$("runner").value="expedition-c2";
  if(survival&&$("economy").value==="hunger-only"&&!bornRunner($("runner").value))$("runner").value=runners["born-learned"]?"born-learned":"born-c2";
  strategyOptions();
  $("population").disabled=legacy||mode==="classic"||hidden;
  if(mode==="classic")$("population").value="4";
  if(hidden)$("population").value="5";
  $("population-row").hidden=legacy;
  $("saboteur-row").hidden=!hidden;$("reveal-row").hidden=!hidden;
  $("voice-row").hidden=legacy;$("abilities-row").hidden=legacy||mode==="classic";
  $("farming-row").hidden=!survival;$("survival-preset-row").hidden=!survival;$("economy-row").hidden=!survival;
  $("predator-row").hidden=!survival||$("survival-preset").value!=="predator-night";
  $("module-row").hidden=!survival;
  for(const name of ["difficulty","schedule","food"])document.querySelector('[name="'+name+'"]').closest("label").hidden=survival;
  $("start").disabled=!version?.matches;
}
function strategyOptions(){
  const expedition=expeditionRunner($("runner").value)&&["survival","warden"].includes($("mode").value);
  for(const item of $("map-size").options)if(Number(item.value)>31)item.hidden=item.disabled=!expedition;
  if(!expedition&&Number($("map-size").value)>31)$("map-size").value="31";
  if(!expedition&&$("economy").value==="activity-based")$("economy").value="balanced";
  $("shared-board-row").hidden=!expedition;
  const strategy=strategyRunner($("runner").value);
  const expanded=strategy&&$("dynamic").value==="expanded";
  $("dynamic-row").hidden=!strategy;
  $("wall-budget-row").hidden=!expanded;
  if(!["survival","warden"].includes($("mode").value))return;
  const admin=$("admin").value;
  const values={...v52?.admins};
  if(strategy){
    for(const key of Object.keys(values))if(key.startsWith("evolution-"))delete values[key];
  }
  if(expanded)Object.assign(values,v52?.strategy_admins);
  if(!longGameRunner($("runner").value)&&!expedition)delete values.residual58;
  options($("admin"),values);
  if(values[admin])$("admin").value=admin;
}
$("dynamic").onchange=strategyOptions;
$("runner").onchange=strategyOptions;
$("mode").onchange=matchupOptions;
$("economy").onchange=matchupOptions;
$("admin").onchange=()=>{
  if($("admin").value==="evolution-admin")document.querySelector('[name="training_modules"]').checked=true;
};
$("survival-preset").onchange=()=>{
  $("predator-row").hidden=$("survival-preset").value!=="predator-night";
};
$("setup").onclick=async()=>{
  try{
    index=await response("/api/v4");
    v5=await response("/api/v5").catch(()=>v5);
    v52=await response("/api/v52").catch(()=>v52);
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
  const survival=["survival","warden"].includes(mode);
  const opts={runner:f.get("runner"),admin:f.get("admin"),size:Number(f.get("size")),
              difficulty:f.get("difficulty"),seed:Number(f.get("seed")),schedule:f.get("schedule"),
              food:f.has("food"),gates:f.has("gates")};
  if(mode!=="v4")Object.assign(opts,{mode,population:Number($("population").value),saboteur:$("saboteur").value,
    communication:f.has("communication"),capabilities:f.has("capabilities")});
  if(survival)Object.assign(opts,{mode:mode==="warden"?"hidden":"specialized",warden:$("saboteur").value,
    preset:f.get("preset"),predator:f.get("predator"),economy:f.get("economy"),
    farming:f.has("farming"),training_modules:f.has("training_modules")});
  if(survival&&strategyRunner(opts.runner)){
    opts.dynamic=f.get("dynamic")==="expanded";
    if(expeditionRunner(opts.runner))opts.shared_board=f.has("shared_board");
    opts.admin_budget=opts.dynamic?Number(f.get("admin_budget")):3;
  }
  $("start").disabled=true;
  $("match-status").textContent="Simulating autonomous match…";
  try{
    const data=await response(mode==="v4"?"/api/v4/matches":survival?"/api/v52/matches":"/api/v5/matches",
      {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(opts)});
    const id="generated-"+Date.now();
    for(const existing of [...$("library").options])if(existing.value.startsWith("generated-"))existing.remove();
    const label="New match · "+opts.seed;
    $("library").prepend(new Option(label,id));
    $("library").value=id;
    $("library").onchange=event=>event.target.value===id?load(data,label):loadPath(event.target.value);
    roleMode=$("reveal").value;
    await load(data,label);
    $("match").close();toggle();
  }catch(error){$("match-status").textContent=error.message;}
  finally{$("start").disabled=false;}
};
document.addEventListener("keydown",e=>{
  if(e.target.matches("button,select,input")||$("match").open||$("daily-report").open)return;
  if(e.code==="Space"){e.preventDefault();toggle();}
  if(e.key==="ArrowLeft"||e.key==="ArrowRight")scrub(Math.floor(cursor)+(e.key==="ArrowRight"?1:-1),true);
});
try{
  index=await response("/api/v4").catch(()=>response("/v4-manifest.json"));
  v5=await response("/api/v5").catch(()=>response("/v5-manifest.json")).catch(()=>null);
  v52=await response("/api/v52").catch(()=>response("/v52-manifest.json")).catch(()=>null);
  options($("runner"),index.runners);options($("admin"),index.admins);
  if(index.runners.trained)$("runner").value="trained";
  const catalog=[...(v52?.recordings??[]),...(v5?.recordings??[]),...index.recordings,...index.legacy];
  options($("library"),Object.fromEntries(catalog.map(path=>[path,labelFor(path)])));
  const path=catalog.find(path=>path.endsWith("/"+query.get("replay"))||path===query.get("replay"))
    ??catalog.find(path=>path.endsWith("/born-17-after.json"))
    ??catalog.find(path=>path.endsWith("/expedition-41.json"))
    ??catalog.find(path=>path.endsWith("/personal-preparation.json"))
    ??catalog.find(path=>path.endsWith("/integrated-skill-run.json"))
    ??catalog.find(path=>path.endsWith("/paired-key-escort-accept.json"))
    ??catalog.find(path=>path.endsWith("/learned-cooperation.json"))
    ??catalog.find(path=>path.endsWith("/dusk-to-dawn.json"))
    ??catalog.find(path=>path.endsWith("/community-learned.json"))??catalog.find(path=>path.endsWith("/farming-teacher.json"))
    ??catalog.find(path=>path.endsWith("/team-learned.json"))??catalog.find(path=>path.endsWith("/field.json"))
    ??catalog.find(path=>path.endsWith("/expedition.json"))??catalog[0];
  if(path){$("library").value=path;await loadPath(path);}
  else notice("No recordings are available. Start a new match.");
}catch(error){notice(error.message);}
requestAnimationFrame(loop);

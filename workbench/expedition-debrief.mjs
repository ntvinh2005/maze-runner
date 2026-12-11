import {at} from "./replay.mjs";

const COLORS={Exploration:"#75b8a2",Cooperation:"#b9a4e5",Recovery:"#7ea9dc",Waiting:"#637887",
  Farming:"#a5be76","Resource delivery":"#edbb79",Mission:"#ecd477","Tactical interruption":"#ed8d80"};
const CAUSES={passive:"Passive",walking:"Walking",sprinting:"Sprinting",farm:"Farming",
  climb:"Climbing",hold:"Guardian restraint",rest:"Rest recovery",sleep:"Sleep recovery"};
const LABELS={food_transfers:"Food transfers",key_transfers:"Key transfers",communication:"Delivered messages",
  commitments:"Accepted commitments",accompanied:"Accompanied movement",assistance:"Observed assistance"};
const TIMED=new Set(["gates_closed","gates_open","speech_delivered","climb_landed","crop_ready","recovered","timeout"]);
const title=s=>String(s??"").replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
const n=x=>typeof x==="number"?Number(x.toFixed(2)).toLocaleString():"Unavailable";
const cell=p=>Array.isArray(p)?p.join(", "):"—";
const element=(tag,text,klass)=>Object.assign(document.createElement(tag),
  {textContent:text??"",className:klass??""});

export function nextReport(replay,from,to,mode,dismissed){
  if(mode==="off")return null;
  const end=replay.frames.length,{ticks,daylight}=replay.rules;
  if(to<=from)return null;
  let day=Math.max(0,Math.floor(from/ticks)-1);
  while(day*ticks<=to){
    for(const [kind,boundary] of [["sunset",day*ticks+daylight],["dawn",(day+1)*ticks]]){
      if((mode===kind||mode==="both")&&boundary>from&&boundary<=to&&boundary<end&&!dismissed.has(boundary))
        return boundary;
    }
    day++;
  }
  return to>=end&&from<end&&!dismissed.has(end)?end:null;
}
function eventFrame(e,end){
  return Math.min(end,e.tick+Number(!TIMED.has(e.kind)));
}
function rangeFor(r,end,cumulative){
  return cumulative?0:Math.max(0,Math.floor(Math.max(0,end-1)/r.rules.ticks)*r.rules.ticks);
}
function records(r,end){return r.expedition?.records?.slice(0,end)??[];}
function history(r,start,end){return r.events.filter(e=>{
  const t=eventFrame(e,r.frames.length);
  return t>start&&t<=end || start===0&&t===0;
});}

export function knowledgeAt(r,i,tick){
  if(!r.expedition)return null;
  const known=new Map(),contacts=new Map(),notes=[];
  function apply(snapshot,stamp){
    if(!snapshot)return;
    for(const [y,x,kind] of snapshot.tiles)known.set(y+","+x,kind);
    for(const c of snapshot.contacts)contacts.set(c.subject,c);
    notes.push(...snapshot.notes);
    return (snapshot.threats??[]).map(p=>({cell:p,tick:stamp}));
  }
  const threats=[...(apply(r.expedition.initial[i],0)??[])];
  for(const [j,frame] of records(r,tick).entries())threats.push(...(apply(frame.knowledge?.[i],j+1)??[]));
  return {known,contacts,notes,threats};
}
function activity(r,i,tick,byTick){
  const before=at(r,tick-1),after=at(r,tick);
  if(before.health?.[i]===0||before.escaped[i])return null;
  const frame=r.frames[tick-1],a=frame.strategy?.runners?.[i],opt=r.expedition?.records[tick-1]?.options?.[i];
  const events=byTick.get(tick)?.filter(e=>e.runner===i||e.receiver===i)??[];
  const goal=(frame.goals?.[i]??"").toLowerCase();
  if(opt?.tactical_override||frame.survival_instinct?.[i]?.tactical)return "Tactical interruption";
  if(events.some(e=>["plant","tend","harvest"].includes(e.kind)))return "Farming";
  if(after.activity?.[i]==="sleep"||after.activity?.[i]==="rest"||events.some(e=>e.kind==="eat"))return "Recovery";
  if(events.some(e=>["give_food","pack"].includes(e.kind))||["deliver food","collect food"].includes(goal))return "Resource delivery";
  if(a?.plans?.some(p=>p.status==="committed")||events.some(e=>e.kind==="escort_step"))return "Cooperation";
  if(["key","exit"].includes(goal)||events.some(e=>["exit_unlocked","escape","key_acquired"].includes(e.kind)))return "Mission";
  const path=r.expedition?.records[tick-1]?.walks[i];
  if(path?.length||before.positions[i].some((v,j)=>v!==after.positions[i][j]))return "Exploration";
  return "Waiting";
}
function blocks(entries){
  const groups=[];
  for(const entry of entries){
    const last=groups.at(-1);
    if(last?.kind===entry)last.ticks++;
    else groups.push({kind:entry,ticks:1});
  }
  return groups;
}
function stats(parent,rows){
  const dl=element("dl","","debrief-stats");
  for(const [k,v] of rows)dl.append(element("dt",k),element("dd",String(v)));
  parent.append(dl);
}
function satietyTimeline(parent,r,i,start,end){
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 420 110");
  svg.setAttribute("aria-label","Satiety over the selected period");
  const make=(tag,attrs,text)=>{
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
    if(text)node.textContent=text;
    svg.append(node);
  };
  for(const satiety of [0,15,40,100]){
    const y=95-.78*satiety;
    make("line",{x1:32,y1:y,x2:410,y2:y,stroke:satiety===15?"#d69b69":"#456064",
      "stroke-dasharray":satiety===15?"4 4":"none"});
    make("text",{x:4,y:y+3,fill:"#dbcfc0","font-size":10},String(satiety));
  }
  const points=[];
  for(let t=start;t<=end;t++){
    const state=at(r,t);
    if(state.health?.[i]<=0||state.escaped?.[i])break;
    const x=32+378*(t-start)/Math.max(1,end-start);
    const y=95-.78*(state.satiety?.[i]??0);
    points.push(x.toFixed(1)+","+y.toFixed(1));
  }
  make("polyline",{points:points.join(" "),fill:"none",stroke:"#f1d38b","stroke-width":2});
  parent.append(svg);
}
function section(parent,label){
  const node=element("section","","debrief-section");
  node.append(element("h3",label));
  parent.append(node);
  return node;
}
function renderTracks(parent,r,start,end,byTick,only){
  const selected=only==null?r.characters:r.characters.filter(c=>c.id===only);
  for(const c of selected){
    const row=element("div","","debrief-track-row");
    const strip=element("div","","debrief-track");
    const counts=new Map();
    const entries=[];
    for(let t=start+1;t<=end;t++){
      const k=activity(r,c.id,t,byTick);
      entries.push(k);
      if(k)counts.set(k,(counts.get(k)??0)+1);
    }
    for(const {kind,ticks} of blocks(entries)){
      const seg=element("span");
      seg.style.flexGrow=ticks;
      seg.style.background=COLORS[kind]??"transparent";
      seg.title=(kind??"Inactive")+" · "+ticks+" ticks";
      strip.append(seg);
    }
    row.append(element("span",c.name),strip);
    parent.append(row);
    if(only!=null)stats(parent,[...counts]);
  }
  const key=element("div","","debrief-legend");
  for(const [label,color] of Object.entries(COLORS)){
    const tag=element("span",label);
    tag.style.setProperty("--legend-color",color);
    key.append(tag);
  }
  parent.append(key);
}
function graph(parent,r,events){
  const select=element("select");
  select.setAttribute("aria-label","Interaction filter");
  select.append(...Object.entries(LABELS).map(([key,label])=>new Option(label,key)));
  const caption=element("p","","debrief-muted");
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 420 200");
  svg.setAttribute("aria-label","Observed interaction graph");
  function paint(){
    const value=select.value;
    const pairs=new Map();
    const messages=new Map(events.filter(e=>e.kind==="speech").map(e=>[e.id,e]));
    for(const e of events){
      const yes={communication:e.kind==="speech_delivered",commitments:e.kind==="speech_delivered"&&e.type==="TASK_ACCEPT",
        food_transfers:e.kind==="give_food",key_transfers:e.kind==="key_transfer",accompanied:e.kind==="escort_step",
        assistance:(e.kind==="task_complete"&&["ration_received","mission_escort"].includes(e.effect))}[value];
      if(!yes)continue;
      const a=e.runner,b=e.receiver??e.carrier??e.peer??messages.get(e.id)?.recipient;
      if(a==null||b==null||a===b)continue;
      const key=[a,b].sort((x,y)=>x-y).join(",");
      pairs.set(key,(pairs.get(key)??0)+1);
    }
    svg.replaceChildren();
    const points=r.characters.map((_,i)=>[210+123*Math.cos(-Math.PI/2+i*Math.PI*2/r.characters.length),
                                          95+67*Math.sin(-Math.PI/2+i*Math.PI*2/r.characters.length)]);
    function svgNode(tag,attrs,text){
      const e=document.createElementNS(svg.namespaceURI,tag);
      for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
      if(text)e.textContent=text;
      svg.append(e);
      return e;
    }
    for(const [key,count] of pairs){
      const [a,b]=key.split(",").map(Number);
      if(!points[a]||!points[b])continue;
      svgNode("line",{x1:points[a][0],y1:points[a][1],x2:points[b][0],y2:points[b][1],
        stroke:"#6ba8a3","stroke-width":1+Math.log1p(count),opacity:.8}).append(
          Object.assign(document.createElementNS(svg.namespaceURI,"title"),{textContent:String(count)}));
    }
    r.characters.forEach((c,i)=>{
      const [x,y]=points[i];
      svgNode("circle",{cx:x,cy:y,r:8,fill:c.color});
      svgNode("text",{x,y:y+25,"text-anchor":"middle",fill:"#f2eee3","font-size":13},c.name);
    });
    caption.textContent=pairs.size?Array.from(pairs,([key,v])=>key.split(",").map(
      id=>r.characters[Number(id)]?.name??"?").join(" ↔ ")+" · "+v).join("   /   "):"No recorded interactions for this filter.";
  }
  parent.append(select,svg,caption);
  select.onchange=paint;paint();
}
function map(parent,r,i,start,end,snapshot){
  const toolbar=element("div","","debrief-map-controls");
  const select=element("select");
  select.setAttribute("aria-label","Map information");
  select.append(new Option("Runner’s Knowledge","known"),new Option("Actual World","actual"));
  const paths=element("select");
  paths.setAttribute("aria-label","Route period");
  paths.append(new Option("Selected day’s path","day"),new Option("Cumulative path","all"));
  if(!snapshot)select.value="actual";
  const canvas=element("canvas");
  canvas.width=600;canvas.height=600;
  canvas.setAttribute("aria-label","Personal expedition map");
  toolbar.append(select,paths);parent.append(toolbar,canvas);
  const legend=element("p","Gold · selected route  /  Green · newly discovered  /  Red · observed creatures  /  Purple · contacts","debrief-muted");
  parent.append(legend);
  function draw(){
    const c=canvas.getContext("2d"),size=r.rules.size,scale=canvas.width/size,known=select.value==="known";
    c.fillStyle="#101921";c.fillRect(0,0,canvas.width,canvas.height);
    if(known&&!snapshot){legend.textContent="Actor knowledge was not recorded for this replay.";return;}
    const board=r.board.map(row=>row.slice());
    const events=history(r,0,end);
    for(const e of events.filter(e=>e.kind==="shift"))if(e.opened&&e.closed){
      board[e.opened[0]][e.opened[1]]=1;board[e.closed[0]][e.closed[1]]=0;
    }
    const newCells=new Set(records(r,end).slice(start).flatMap(f=>
      (f.knowledge?.[i]?.tiles??[]).filter(row=>row[3]&&row[2]!=="wall").map(row=>row.slice(0,2).join(","))));
    function tile(y,x,color){
      c.fillStyle=color;c.fillRect(x*scale,y*scale,scale,scale);
    }
    function mark(p,color,ratio=.3){
      if(!p)return;
      c.fillStyle=color;c.beginPath();c.arc((p[1]+.5)*scale,(p[0]+.5)*scale,scale*ratio,0,2*Math.PI);c.fill();
    }
    for(let y=0;y<size;y++)for(let x=0;x<size;x++){
      const key=y+","+x;
      const state=known?snapshot.known.get(key):board[y][x]?"floor":"wall";
      if(state==null)continue;
      tile(y,x,state==="wall"?"#263641":newCells.has(key)?"#46715d":state==="glade"?"#5d6a58":"#364b55");
      if(["key","exit"].includes(state))mark([y,x],state==="key"?"#ffe08b":"#60e1c6");
    }
    if(!known){
      for(const plot of r.layout?.farm??[])mark(plot,"#97cc79");
      mark(r.layout?.store,"#d8a776");
      mark(r.layout?.exit,"#60e1c6");
      mark(at(r,end).key,"#ffe08b");
      for(const e of events.filter(e=>e.kind==="shift"&&eventFrame(e,r.frames.length)>start))
        mark(e.closed,"#ffad83",.22);
    }
    if(known){
      for(const e of snapshot.notes.filter(e=>["KEY_FOUND","EXIT_FOUND","EXIT_UNLOCKED","FOOD_AVAILABLE"].includes(e.type)))
        mark(e.cell,e.type==="KEY_FOUND"?"#ffe08b":e.type==="FOOD_AVAILABLE"?"#d8a776":"#60e1c6",.19);
    }
    if(snapshot){
      for(const e of snapshot.threats.filter(t=>t.tick>start))mark(e.cell,"#ff827c",.14);
      for(const contact of snapshot.contacts.values())mark(contact.cell,"#ceb7fa",.24);
    }
    const begin=paths.value==="all"?0:start;
    c.strokeStyle="#ffd77d";c.lineWidth=Math.max(1.6,scale*.16);c.lineJoin="round";c.beginPath();
    const initial=at(r,begin).positions[i];c.moveTo((initial[1]+.5)*scale,(initial[0]+.5)*scale);
    for(let t=begin+1;t<=end;t++){
      const path=r.expedition?.records[t-1]?.walks[i]??[];
      for(const p of [...path,at(r,t).positions[i]])c.lineTo((p[1]+.5)*scale,(p[0]+.5)*scale);
    }
    c.stroke();mark(at(r,end).positions[i],"#ffe6a7",.22);
  }
  select.onchange=paths.onchange=draw;draw();
}

export class Debrief {
  constructor(dialog,{open,jump,close}){
    Object.assign(this,{dialog,onOpen:open,jump,onClose:close,tab:"overview",expanded:false,current:null});
    this.dismissed=new Set();
    this.saved=new Map();
    this.body=dialog.querySelector(".debrief-body");
    this.tabs=dialog.querySelector(".debrief-tabs");
    dialog.querySelectorAll("[data-report-close]").forEach(b=>b.onclick=()=>dialog.close());
    dialog.querySelector("[data-report-previous]").onclick=()=>this.shift(-1);
    dialog.querySelector("[data-report-next]").onclick=()=>this.shift(1);
    dialog.querySelector("[data-report-scope]").onchange=e=>{
      this.expanded=e.target.checked;this.render();
    };
    dialog.onclose=()=>{
      this.remember();
      if(this.jumping){this.jumping=false;return;}
      this.onClose(this.resume);
    };
  }
  load(replay){
    this.r=replay;this.dismissed.clear();this.saved.clear();this.current=null;
    this.expanded=false;this.tab="overview";
    if(this.dialog.open){this.jumping=true;this.dialog.close();}
  }
  show(end,resume=false,automatic=false){
    this.current=end;
    if(automatic)this.dismissed.add(end);
    this.resume=resume;
    const prior=this.saved.get(end);
    this.tab=prior?.tab??this.tab;
    this.expanded=prior?.expanded??false;
    this.onOpen();
    this.render(prior?.scroll??0);
    if(!this.dialog.open)this.dialog.showModal();
  }
  remember(){
    this.saved.set(this.current,{tab:this.tab,scroll:this.body.scrollTop,expanded:this.expanded});
  }
  shift(direction){
    this.remember();
    const days=this.boundaries();
    const next=direction<0?days.filter(t=>t<this.current).at(-1):days.find(t=>t>this.current);
    if(next!=null)this.show(next,this.resume);
  }
  boundaries(){
    const {r}=this,limit=this.limit??r.frames.length;
    const days=[];
    for(let day=0;day*r.rules.ticks<=limit;day++){
      for(const tick of [day*r.rules.ticks+r.rules.daylight,(day+1)*r.rules.ticks])if(tick<=limit)days.push(tick);
    }
    if(r.frames.length<=limit&&!days.includes(r.frames.length))days.push(r.frames.length);
    return days;
  }
  render(scroll=0){
    const r=this.r,end=this.current,start=rangeFor(r,end,this.expanded);
    const day=Math.max(1,Math.ceil(end/r.rules.ticks));
    this.dialog.querySelector("h2").textContent=end===r.frames.length?"Final match report":"Day "+day+" debrief";
    this.dialog.querySelector(".debrief-period").textContent="Ticks "+start+"–"+end+" · "+r.rules.size+" × "+r.rules.size;
    this.dialog.querySelector("[data-report-scope]").checked=this.expanded;
    this.dialog.querySelector("[data-report-previous]").disabled=!this.boundaries().some(t=>t<end);
    this.dialog.querySelector("[data-report-next]").disabled=!this.boundaries().some(t=>t>end);
    const tabs=[["overview","Overview"],...r.characters.map(c=>[String(c.id),c.name]),["admin","Administrator"]];
    this.tabs.replaceChildren(...tabs.map(([tab,label])=>{
      const b=element("button",label);
      b.type="button";b.setAttribute("role","tab");b.setAttribute("aria-selected",String(tab===this.tab));
      if(r.characters[Number(tab)])b.style.setProperty("--character",r.characters[Number(tab)].color);
      b.onclick=()=>{this.tab=tab;this.render();};
      return b;
    }));
    this.body.replaceChildren();
    const events=history(r,start,end),byTick=new Map();
    for(const e of events){
      const tick=eventFrame(e,r.frames.length);
      if(!byTick.has(tick))byTick.set(tick,[]);
      byTick.get(tick).push(e);
    }
    if(this.tab==="overview")this.overview(r,start,end,events,byTick);
    else if(this.tab==="admin")this.administrator(r,start,end,events);
    else this.runner(r,Number(this.tab),start,end,events,byTick);
    this.body.scrollTop=scroll;
  }
  overview(r,start,end,events,byTick){
    const current=at(r,end);
    const reward=records(r,end).slice(start).reduce((a,f)=>a+Object.values(f.reward).reduce((s,x)=>s+x,0),0);
    stats(this.body,[["Active",current.health?.filter((hp,i)=>hp>0&&!current.escaped[i]).length??"Unavailable"],
      ["Escaped",current.escaped.filter(Boolean).length],["Surviving",current.health?.filter(hp=>hp>0).length??"Unavailable"],
      ["Pantry",current.food??"Unavailable"],["Exit",current.open?"Open":"Locked"],
      ["Loyal reward",r.expedition?n(reward):"Unavailable"]]);
    renderTracks(section(this.body,"Activity timeline"),r,start,end,byTick,null);
    graph(section(this.body,"Team interactions"),r,events);
    const daily=section(this.body,"Expedition history");
    const rec=records(r,end);
    for(let a=0;a<end;a+=r.rules.ticks){
      const b=Math.min(end,a+r.rules.ticks),state=at(r,b),log=history(r,a,b);
      const discovered=rec.slice(a,b).reduce((sum,f)=>sum+(f.knowledge??[]).reduce((num,k)=>
        num+(k?.tiles.filter(d=>d[3]&&d[2]!=="wall").length??0),0),0);
      daily.append(element("p","Day "+(1+Math.floor(a/r.rules.ticks))+" · "+state.escaped.filter(Boolean).length+
        " escaped · "+(r.expedition?discovered+" new personal cells · ":"")+
        log.filter(e=>e.kind==="eat").length+" meals · "+log.filter(e=>e.kind==="shift").length+" wall shifts"));
    }
    const patterns=section(this.body,"Recorded patterns");
    stats(patterns,[["Food transfers",events.filter(e=>e.kind==="give_food").length],
      ["Recorded accompanied steps",events.filter(e=>e.kind==="escort_step").length],
      ["Completed joint expedition records",events.filter(e=>e.effect==="reached_field_target").length],
      ["Delivered exit reports",events.filter(e=>e.kind==="speech_delivered"&&e.type.startsWith("EXIT_")).length]]);
  }
  runner(r,i,start,end,events,byTick){
    if(!r.characters[i])return;
    const a=at(r,start),b=at(r,end);
    const scoped=events.filter(e=>e.runner===i||e.receiver===i||e.peer===i||e.carrier===i);
    const rec=records(r,end).slice(start);
    const changes=rec.flatMap(f=>f.knowledge?.[i]?.tiles??[]);
    const walk=r.expedition?rec.reduce((sum,f)=>sum+f.walks[i].length,0):"Unavailable";
    const status=b.escaped[i]?"Escaped":b.health?.[i]===0?"Eliminated":title(b.activity?.[i]??"Active");
    const hungerOnly=r.rules.economy==="hunger-only";
    const activeTicks=r.frames.slice(start,end).filter(f=>!f.state.escaped[i]&&f.state.health?.[i]>0).length;
    const hungerStats=[["Meals",scoped.filter(e=>e.kind==="eat").length],
      ["Rations packed",scoped.filter(e=>e.kind==="pack").length],
      ["Rations shared",scoped.filter(e=>e.kind==="give_food"&&e.runner===i).length],
      ["Starving ticks",r.frames.slice(start,end).filter(f=>f.state.starved?.[i]&&!f.state.escaped[i]&&f.state.health[i]>0).length],
      ["Recoveries",scoped.filter(e=>e.kind==="recovered").length],
      ["Steps per active tick",typeof walk==="number"&&activeTicks?n(walk/activeTicks):"Unavailable"],
      ["Keys acquired",scoped.filter(e=>e.kind==="key_acquired").length],
      ["Exit unlocks",scoped.filter(e=>e.kind==="exit_unlocked").length]];
    stats(this.body,[["Capability",title(r.characters[i].capability)],["Status",status],
      ["Health",n(a.health?.[i])+" → "+n(b.health?.[i])],
      ...(hungerOnly?hungerStats:[["Energy",n(a.energy?.[i])+" → "+n(b.energy?.[i])]]),
      ["Satiety",n(a.satiety?.[i])+" → "+n(b.satiety?.[i])],["Rations",b.ration?.[i]??"Unavailable"],
      ["Walking and sprint steps",walk],["New navigable cells",r.expedition?changes.filter(x=>x[3]&&x[2]!=="wall").length:"Unavailable"],
      ["Messages sent",scoped.filter(e=>e.kind==="speech"&&e.runner===i).length],
      ["Messages received",scoped.filter(e=>e.kind==="speech_delivered"&&e.receiver===i).length],
      ["Damage events",scoped.filter(e=>e.kind==="hit").length]]);
    renderTracks(section(this.body,"Activity distribution"),r,start,end,byTick,i);
    if(hungerOnly)satietyTimeline(section(this.body,"Satiety timeline"),r,i,start,end);
    const ledger=hungerOnly?null:section(this.body,"Energy ledger");
    if(ledger&&!r.expedition)ledger.append(element("p","Energy causes were not recorded."));
    else if(ledger){
      const entries=rec.flatMap(f=>f.energy[i]);
      const movement=Object.entries(CAUSES).map(([k,label])=>[label,n(entries.filter(a=>a[0]===k).reduce((s,a)=>s+a[2],0))]);
      const nominal=entries.reduce((s,a)=>s+a[1],0),actual=entries.reduce((s,a)=>s+a[2],0);
      stats(ledger,[...movement,["Net nominal",n(nominal)],["Net after clamping",n(actual)]]);
    }
    const snapshot=knowledgeAt(r,i,end);
    map(section(this.body,"Personal expedition map"),r,i,start,end,snapshot);
    const social=section(this.body,"Social history · actor evidence");
    if(!snapshot)social.append(element("p","Personal social evidence was not recorded."));
    else{
      for(const c of snapshot.contacts.values())social.append(element("p",
        (r.characters[c.subject]?.name??"Unknown")+" · "+title(c.capability)+" · last observed at T"+c.tick+
        " · "+cell(c.cell)+" · "+c.health+" HP · "+title(c.activity)+(c.key?" · carrying a key":"")));
      for(const e of snapshot.notes.slice(-35).reverse())this.event(social,e.tick,i,
        title(e.type)+" · "+(r.characters[e.subject]?.name??"Unknown")+" · "+e.provenance+
        " · "+(r.characters[e.source]?.name??"Unknown")+" · "+cell(e.cell)+
        (e.observed==null?"":" · observed T"+e.observed));
      if(!snapshot.contacts.size&&!snapshot.notes.length)social.append(element("p","No observations recorded."));
    }
    const plans=section(this.body,"Plans and options");
    const own=r.frames[end-1]?.strategy?.runners?.[i]?.plans??[];
    for(const p of own)plans.append(element("p",title(p.kind)+" #"+p.id+" · "+p.status+
      " · "+cell(p.target)+" · T"+p.created+"–"+p.expires));
    const options=rec.flatMap(f=>f.options[i]??[]).filter(p=>(p.event??p.commitment)!=="continue"||
      (p.speech&&p.speech!=="NO_MESSAGE")||(p.interaction&&p.interaction!=="none"));
    for(const opt of options.slice(-40).reverse())this.event(plans,(opt.tick??end-1)+1,i,title(opt.event??opt.commitment)+" · "+
      title(opt.selected??opt.kind??opt.goal)+(opt.speech&&opt.speech!=="NO_MESSAGE"?" · "+title(opt.speech):"")+(opt.interaction&&opt.interaction!=="none"?" · "+title(opt.interaction):"")+(opt.eta==null?"":" · "+opt.eta+" tick ETA")+
      (opt.target?" · "+cell(opt.target):"")+(opt.tactical_override?" · tactical override":""));
    const latest=section(this.body,"Notable events");
    for(const e of scoped.filter(e=>!["speech","speech_delivered","sprint"].includes(e.kind)).slice(-40).reverse())
      this.event(latest,eventFrame(e,r.frames.length),i,title(e.kind)+(e.source?" · "+title(e.source):""));
  }
  administrator(r,start,end,events){
    const admin=events.filter(e=>e.kind.startsWith("shift"));
    stats(this.body,[["Policy",r.policies.admin],["Opening budget",at(r,start).budget??"Unavailable"],
      ["Remaining budget",at(r,end).budget??"Unavailable"],["Applied swaps",admin.filter(e=>e.kind==="shift").length],
      ["Warnings",admin.filter(e=>e.kind==="shift_warning").length],["Cancelled",admin.filter(e=>e.kind==="shift_cancelled").length]]);
    const log=section(this.body,"Wall transactions");
    for(const e of admin)this.event(log,eventFrame(e,r.frames.length),null,title(e.kind)+" · "+cell(e.closed??e.cell));
  }
  event(parent,tick,who,label){
    const b=element("button","T"+tick+"  "+label,"debrief-event");
    b.type="button";b.onclick=()=>{
      this.remember();
      this.jumping=true;this.dialog.close();
      this.jump(tick,who);
    };
    parent.append(b);
  }
}

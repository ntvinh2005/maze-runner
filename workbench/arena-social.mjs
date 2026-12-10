import {COLORS,NAMES} from "./replay.mjs";

const $=id=>document.getElementById(id);

export class Conversation {
  constructor(replay){
    this.replay=replay;
    this.lines=replay.events.filter(e=>e.kind==="speech");
    this.deliveries=new Map();
    for(const e of replay.events){
      if(e.kind!=="speech_delivered")continue;
      if(!this.deliveries.has(e.id))this.deliveries.set(e.id,[]);
      this.deliveries.get(e.id).push(e);
    }
    this.bubbles=new Map();
    this.filterKey="";
    $("speech-bubbles").replaceChildren();
  }

  eligible(e,t,selected,local){
    return e.tick<=t && (!local||e.runner===selected||
      this.deliveries.get(e.id)?.some(d=>d.receiver===selected&&d.tick<=t));
  }

  updateLog(t,selected,local,jump){
    const key=[Math.floor(t),selected,local,$("conversation").open].join("/");
    if(key===this.filterKey)return;
    this.filterKey=key;
    if(!$("conversation").open)return;
    const items=this.lines.filter(e=>this.eligible(e,t,selected,local)).slice(-24).reverse();
    $("transcript").replaceChildren(...items.map(e=>{
      const li=document.createElement("li"),button=document.createElement("button");
      const label=document.createElement("span"),detail=document.createElement("small");
      const hear=(this.deliveries.get(e.id)??[]).filter(d=>d.tick<=t);
      const pending=t<e.tick+this.replay.rules.delivery_delay;
      const identity=this.replay.characters?.[e.runner]?.name??NAMES[e.runner];
      label.textContent=identity+" · "+e.text;
      detail.textContent="T"+e.tick+" · "+e.confidence+" · "+(hear.length?
        hear.map(d=>(NAMES[d.receiver]??"Runner")+" heard T"+d.tick).join(", "):
        pending?"sent":"no delivery")+(e.reply?" · reply to #"+e.reply:"");
      button.title=e.type+" · evidence observed at "+e.observed;
      button.onclick=()=>jump(e.tick,e.runner);
      button.append(label,detail);li.append(button);
      return li;
    }));
  }

  draw(t,view,selected,local,camera){
    const visible=this.lines.filter(e=>t-e.tick<5.4&&this.eligible(e,t,selected,local)).reverse();
    const speakers=new Set(), displayed=new Set(), screen=[];
    for(const e of visible){
      if(speakers.has(e.runner)||displayed.size>=4)continue;
      const p=view.speechAnchor?.(e.runner)??(camera==="first"&&selected===e.runner?{x:52,y:76}:null);
      if(!p)continue;
      speakers.add(e.runner);displayed.add(e.id);
      let box=this.bubbles.get(e.id);
      if(!box){
        box=document.createElement("div");box.className="speech-bubble";box.dataset.message=String(e.id);
        const name=document.createElement("strong"), spoken=document.createElement("span");
        const color=this.replay.characters?.[e.runner]?.color??COLORS[e.runner];
        name.textContent=this.replay.characters?.[e.runner]?.name??NAMES[e.runner];
        name.style.color=color;spoken.textContent=e.text;
        box.style.setProperty("--speaker",color);box.append(name,spoken);
        $("speech-bubbles").append(box);this.bubbles.set(e.id,box);
      }
      const width=$("arena").clientWidth;
      const x=Math.max(width<540?23:11,Math.min(width<540?77:89,p.x));
      let y=Math.max(12,Math.min(84,p.y));
      while(screen.some(q=>Math.abs(q.x-x)<(width<540?49:25)&&Math.abs(q.y-y)<12)&&y>23)y-=12;
      screen.push({x,y});
      box.style.left=x+"%";box.style.top=y+"%";
      box.style.opacity=String(Math.max(0,Math.min(1,(5.4-(t-e.tick))*1.4)));
    }
    for(const [id,box] of this.bubbles){
      if(displayed.has(id))continue;
      box.remove();this.bubbles.delete(id);
    }
  }
}

export function verdict(replay,t,revealed){
  const target=$("verdict");
  target.replaceChildren();
  const info=replay.spectator;
  if(!info||info.saboteur===null){
    target.hidden=true;return;
  }
  const terminal=t>=info.reveal_tick;
  const exposure=replay.events.find(e=>e.kind==="exposure"&&e.tick<=t);
  target.hidden=!(terminal||revealed||exposure);
  if(target.hidden)return;
  const title=document.createElement("strong"), paragraph=document.createElement("p");
  const role=info.role??"Saboteur";
  title.textContent=(replay.characters[info.saboteur]?.name??"Runner")+" is the "+role;
  const o=replay.outcome;
  paragraph.textContent=terminal
    ? "Alive "+o.survived+"/5 · Escaped "+o.escaped+" · Formal exposure "+(o.exposed?"yes":"no")
      +" · Loyal team "+(o.success?"won":"fell short")+" · Administrator "+(o.administrator_win?"won":"fell short")
      +" · "+role+" "+(o.saboteur_win?"won":"fell short")
    : exposure?"Exposed at T"+exposure.tick+(exposure.cause?" after corroborated key withholding.":" at a hearing."):
      "Objective: keep everyone alive, prevent every escape, and avoid formal exposure.";
  const policy=document.createElement("small");
  policy.textContent=info.hidden_policy+(info.detector?" · "+info.detector+" ballots":"");
  target.append(title,policy,paragraph);
  const ballots=replay.events.filter(e=>e.kind==="ballot"&&e.tick<=t);
  if(ballots.length){
    const latestTick=ballots.at(-1).tick;
    const batch=ballots.filter(e=>e.tick===latestTick);
    const vote=document.createElement("small");
    vote.textContent="Hearing T"+latestTick+" · "+batch.map(e=>
      NAMES[e.runner]+" → "+(e.target<0?"no evidence":NAMES[e.target])).join(" · ");
    target.append(vote);
  }
}

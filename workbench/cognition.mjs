import {render} from "./paint.mjs";
import {NAMES} from "./replay.mjs";

const key=(y,x)=>`${y},${x}`;
const colors={glade:"#91ab75",relic:"#f0c477",exit:"#80d6c8",plate:"#c9a4dd",gate:"#a6b9a8"};
const glyphs={glade:"G",relic:"◆",exit:"↗",plate:"◉",gate:"‖"};
let spectator;

export function cognitionAt(replay,tick,agent){
  const stream=replay.cognition;
  const snap=stream?.frames.findLast(f=>f.agent===agent&&f.tick<=tick);
  if(!snap)return null;
  return {snap,goal:stream.goals.find(d=>d.agent===agent&&d.tick===snap.selected)};
}

function legend(ctx,x,y,size,text,color){
  ctx.fillStyle=color;
  ctx.font=`700 ${size}px system-ui`;
  ctx.fillText(text,x,y);
}

function knowledge(ctx,snap,x,y,w,h,agent){
  const {memory,route}=snap;
  const current=new Set(memory.visible.map(([y,x])=>key(y,x)));
  const rows=memory.cells.map(c=>c[0]),cols=memory.cells.map(c=>c[1]);
  const minY=Math.min(...rows)-1,minX=Math.min(...cols)-1;
  const height=Math.max(...rows)-minY+2,width=Math.max(...cols)-minX+2;
  const unit=Math.min(w*.93/width,h*.73/height);
  const left=x+(w-width*unit)/2,top=y+h*.1+(h*.73-height*unit)/2;
  const box=(r,c)=>[left+(c-minX)*unit,top+(r-minY)*unit];
  const center=(r,c)=>box(r,c).map(v=>v+unit/2);
  ctx.fillStyle="#101917";ctx.fillRect(x,y,w,h);
  legend(ctx,x+w*.05,y+h*.07,w*.032,`${NAMES[agent].toUpperCase()} / PERSONAL MAP`,"#edca81");
  ctx.fillStyle="#172222";ctx.fillRect(left,top,width*unit,height*unit);
  for(const [r,c,blocked,feature,seen,visits] of memory.cells){
    const [px,py]=box(r,c);
    const visible=current.has(key(r,c));
    const stale=seen<memory.stale_since&&!visible;
    ctx.fillStyle=blocked?(visible?"#576356":"#323a35"):(visible?"#405a46":"#263d34");
    ctx.fillRect(px+.6,py+.6,unit-1.2,unit-1.2);
    if(stale){ctx.strokeStyle="#b08c62";ctx.setLineDash([3,3]);ctx.strokeRect(px+2,py+2,unit-4,unit-4);ctx.setLineDash([]);}
    if(visits&&!blocked){ctx.fillStyle="#d4c39d";ctx.fillRect(px+unit*.19,py+unit*.75,unit*.12,unit*.10);}
    if(glyphs[feature])legend(ctx,px+unit*.28,py+unit*.68,unit*.48,glyphs[feature],colors[feature]);
  }
  for(const [r,c] of memory.threats){
    const [px,py]=center(r,c);
    ctx.strokeStyle="#e29588";ctx.beginPath();ctx.arc(px,py,unit*.32,0,2*Math.PI);ctx.stroke();
  }
  if(route.length){
    ctx.beginPath();ctx.moveTo(...center(...memory.position));
    for(const point of route)ctx.lineTo(...center(...point));
    ctx.strokeStyle="#e0bc68";ctx.lineWidth=Math.max(2,unit*.09);ctx.stroke();
  }
  const [px,py]=center(...memory.position);
  ctx.fillStyle="#f1d493";ctx.beginPath();ctx.arc(px,py,unit*.19,0,2*Math.PI);ctx.fill();
  legend(ctx,x+w*.05,y+h*.89,w*.023,"Light · observed now     Dark · remembered","#cad4c1");
  legend(ctx,x+w*.05,y+h*.94,w*.023,"Dashed · may be stale     Gold · planned route","#e0bc68");
}

export function drawCognition(canvas,replay,cursor,agent,mode){
  const ctx=canvas.getContext("2d"),n=canvas.width;
  const entry=cognitionAt(replay,Math.floor(cursor),agent);
  ctx.fillStyle="#101917";ctx.fillRect(0,0,n,n);
  if(!entry){
    legend(ctx,n*.15,n*.49,n*.035,"Personal memory not recorded","#edca81");
    return;
  }
  if(mode==="split"){
    spectator??=document.createElement("canvas");
    spectator.width=spectator.height=n;
    render(spectator,replay,cursor,{selected:agent});
    ctx.drawImage(spectator,0,n*.25,n*.50,n*.50);
    legend(ctx,n*.035,n*.23,n*.020,"SPECTATOR / WORLD STATE","#dce9cc");
    knowledge(ctx,entry.snap,n*.50,n*.22,n*.50,n*.56,agent);
  }else{
    knowledge(ctx,entry.snap,0,0,n,n,agent);
  }
}


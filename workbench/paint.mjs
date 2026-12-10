import {at, boardAt, COLORS} from "./replay.mjs";

const TAU = Math.PI*2;
function noise(x,y,k=0) {
  let i = Math.imul(x+83,73856093)^Math.imul(y+109,19349663)^Math.imul(k+1,83492791);
  i = Math.imul(i^(i>>>16),0x45d9f3b);
  return ((i^(i>>>16))>>>0)/4294967296;
}
function shape(ctx, points, fill, stroke, width=1) {
  ctx.beginPath();
  for (const [i,[x,y]] of points.entries()) i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
  ctx.closePath();
  if(fill){ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
}
function dot(ctx,x,y,r,color) {
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,TAU);ctx.fill();
}
function line(ctx,points,color,width){
  ctx.beginPath();ctx.moveTo(...points[0]);
  for(const p of points.slice(1))ctx.lineTo(...p);
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
}
export function cat(ctx,x,y,size,color,id,selected=false,motion={}){
  ctx.save();
  ctx.translate(x,y);ctx.scale(size,size);
  ctx.fillStyle="#101810af";ctx.beginPath();ctx.ellipse(.055,.315,.36,.135,0,0,TAU);ctx.fill();
  ctx.translate(0,motion.walk?-.05*Math.abs(Math.sin(motion.phase)):.019*Math.sin(motion.phase??0));
  if(motion.direction<0)ctx.scale(-1,1);
  if(motion.stagger)ctx.rotate(.18*Math.sin((motion.phase??0)*2));
  ctx.lineCap="round";
  ctx.beginPath();ctx.moveTo(.16,.21);ctx.bezierCurveTo(.58,.28,.52,-.13,.38,-.1);
  ctx.strokeStyle="#17251a";ctx.lineWidth=.15;ctx.stroke();
  ctx.strokeStyle=color;ctx.lineWidth=.087;ctx.stroke();
  shape(ctx,[[-.29,.28],[-.2,.01],[.19,.04],[.29,.27],[.05,.35],[-.22,.34]],color,"#202519",.043);
  const stride=motion.walk?.065*Math.sin(motion.phase):0;
  for(const side of [-1,1])dot(ctx,side*(.14+stride),.30+side*stride,.076,color);
  shape(ctx,[[-.27,-.09],[-.31,-.41],[-.07,-.29],[.13,-.3],[.28,-.44],[.32,-.09],
             [.24,.11],[.08,.19],[-.14,.17],[-.29,.064]],color,"#263021",.037);
  shape(ctx,[[-.27,-.35],[-.18,-.26],[-.26,-.21]],"#674e40");
  shape(ctx,[[.259,-.36],[.283,-.22],[.17,-.24]],"#674e40");
  dot(ctx,-.123,-.054,.034,"#233027");dot(ctx,.119,-.06,.034,"#233027");
  shape(ctx,[[-.047,.017],[.043,.014],[0,.068]],"#76554a");
  line(ctx,[[-.18,.147],[.13,.186],[.23,.149]],"#445044",.068);
  dot(ctx,.173,.198,.048,"#ede5c0");
  if(motion.impact){
    ctx.strokeStyle="#f5a384";ctx.lineWidth=.035;ctx.beginPath();
    ctx.arc(0,-.03,.5+motion.impact*.31,0,TAU);ctx.stroke();
  }
  ctx.font="bold .16px monospace";ctx.textAlign="center";ctx.fillStyle="#223123";ctx.fillText(String(id+1),0,.315);
  if(selected){
    ctx.strokeStyle="#f4df9b";ctx.lineWidth=.026;ctx.setLineDash([.055,.05]);
    ctx.beginPath();ctx.arc(0,-.03,.5,0,TAU);ctx.stroke();
  }
  ctx.restore();
}
function stone(ctx,x,y,s,i,j,height=1){
  if(height<=0)return;
  ctx.save();
  ctx.translate(x,y+.77*s*(1-height));ctx.scale(1,height);
  x=0;y=0;
  const tone = 79+Math.floor(noise(i,j)*27);
  ctx.fillStyle="#07130e55";ctx.fillRect(x+.1*s,y+.25*s,.9*s,.75*s);
  ctx.fillStyle="#101b15";ctx.fillRect(x+.04*s,y+.14*s,.93*s,.86*s);
  ctx.fillStyle=`rgb(${tone-14},${tone-4},${tone-14})`;ctx.fillRect(x+.065*s,y+.12*s,.87*s,.75*s);
  shape(ctx,[[x+.08*s,y+.11*s],[x+.14*s,y+.035*s],[x+.84*s,y+.035*s],
             [x+.93*s,y+.11*s],[x+.88*s,y+.43*s],[x+.12*s,y+.49*s]],
        `rgb(${tone+8},${tone+15},${tone+1})`);
  line(ctx,[[x+.13*s,y+.13*s],[x+.85*s,y+.13*s]],"#b2b29165",s*.027);
  line(ctx,[[x+.48*s,y+.18*s],[x+.42*s,y+.35*s],[x+.55*s,y+.48*s]],"#28382f70",s*.024);
  for(let k=0;k<7;k++)dot(ctx,x+(noise(i,j,k)*.78+.11)*s,y+(noise(j,k,i)*.43+.14)*s,
                         s*.025, k%3===0 ? "#b1ae7d58" : "#324b326a");
  for(let k=0;k<5;k++)dot(ctx,(.12+noise(j,i,k)*.72)*s,(.38+noise(i,k,j)*.19)*s,
                         .022*s,"#78926085");
  ctx.restore();
}
function place(ctx,x,y,s,tile,open){
  ctx.save();ctx.translate(x,y);ctx.scale(s,s);
  if(tile==="plate"){
    shape(ctx,[[.19,.51],[.48,.29],[.79,.51],[.8,.61],[.5,.82],[.19,.63]],
          open?"#7aab8b":"#9d8d56","#14261b",.04);
    shape(ctx,[[.25,.5],[.49,.35],[.73,.5],[.49,.67]],open?"#b9d4ad":"#d1b978","#403c2b",.02);
    line(ctx,[[.37,.5],[.61,.5]],"#4b4836",.033);
  } else if(tile==="relic") {
    dot(ctx,.5,.52,.35,"#daad5c23");
    shape(ctx,[[.5,.17],[.73,.42],[.67,.68],[.5,.83],[.33,.68],[.27,.42]],"#d3a554","#2e301d",.045);
    shape(ctx,[[.5,.19],[.61,.43],[.5,.69],[.4,.43]],"#ffe5a0");
    line(ctx,[[.5,.19],[.5,.7]],"#9e6637",.029);
  } else{
    const edge = open?"#91b38a":"#d4ad6c";
    ctx.strokeStyle=edge;ctx.lineWidth=.09;ctx.beginPath();
    ctx.moveTo(.21,.82);ctx.lineTo(.21,.36);ctx.quadraticCurveTo(.5,.04,.79,.36);ctx.lineTo(.79,.82);ctx.stroke();
    if(!open) {
      for (const col of [.35,.5,.65]) line(ctx,[[col,.34],[col,.75]],edge,.049);
    } else if(tile==="exit") {
      shape(ctx,[[.37,.57],[.49,.43],[.63,.57],[.56,.57],[.56,.77],[.43,.77],[.43,.57]],"#c3dabc");
    }
  }
  ctx.restore();
}

export function monster(ctx,x,y,size,motion={}){
  ctx.save();
  ctx.translate(x,y);
  ctx.scale(size*(motion.direction<0?-1:1),size);
  ctx.fillStyle="#0a101578";ctx.beginPath();ctx.ellipse(0,.3,.48,.18,0,0,TAU);ctx.fill();
  if(motion.spawn)ctx.globalAlpha=.35+.65*motion.spawn;
  shape(ctx,[[-.37,.23],[-.33,-.18],[0,-.34],[.34,-.15],[.41,.34],[.17,.43],[0,.30],[-.22,.42]],
        "#292838","#171b26",.04);
  shape(ctx,[[-.48,.28],[-.36,-.24],[-.21,-.11],[0,-.44],[.22,-.13],[.39,-.27],[.49,.28],[0,.16]],
        "#463740","#ab7d75",.035);
  dot(ctx,-.13,-.04,.044,"#ffd5a5");
  dot(ctx,.13,-.04,.044,"#ffd5a5");
  if(motion.attack){
    line(ctx,[[.16,.24],[.52,.19],[.66,.04]],"#f09b92",.043);
    line(ctx,[[.20,.33],[.55,.29],[.73,.15]],"#b86f77",.026);
  }
  ctx.restore();
}

function speechBubbles(ctx,items,data,left,top,right,bottom){
  const boxes=[];
  const translated={"Relic nearby":"Thấy cổ vật","Relic sighting":"Thấy cổ vật",
    "Patrol nearby":"Thấy quái","Patrol sighting":"Thấy quái","Retreat time":"Về Glade","Retreat":"Về Glade"};
  ctx.save();
  ctx.font="bold 22px system-ui, sans-serif";
  ctx.textAlign="center";
  ctx.textBaseline="middle";
  for(const {x,y,signal,id} of items){
    const label=data.radio_labels?.[signal];
    const message=translated[label]??label??`Tín hiệu ${signal}`;
    const width=ctx.measureText(message).width+22, height=34;
    const boxX=Math.max(left+3,Math.min(right-width-3,x-width/2));
    const preferred=y-height-10;
    const offsets=[0,-40,40,-80,80,-120,120];
    const candidates=offsets.map(offset=>Math.max(top+4,Math.min(bottom-height-4,preferred+offset)));
    const boxY=candidates.find(c=>boxes.every(b=>boxX+width+3<b.x||boxX>b.x+b.width+3||
      c+height+3<b.y||c>b.y+height+3))??candidates[0];
    boxes.push({x:boxX,y:boxY,width});
    const fromX=Math.max(boxX+9,Math.min(boxX+width-9,x));
    const fromY=boxY<y?boxY+height:boxY;
    line(ctx,[[fromX,fromY],[x,y]],COLORS[id],2.5);
    ctx.beginPath();ctx.roundRect(boxX,boxY,width,height,8);
    ctx.fillStyle="#182722";ctx.fill();
    ctx.lineWidth=2;ctx.strokeStyle=COLORS[id];ctx.stroke();
    ctx.fillStyle="#fff3d6";ctx.fillText(message,boxX+width/2,boxY+height/2+.5);
  }
  ctx.restore();
}

export function render(canvas,data,tick,options={}){
  const ctx = canvas.getContext("2d");
  const size = canvas.width;
  const n = data.rules.size;
  const whole = Math.floor(tick);
  const state = at(data,whole);
  const upcoming = at(data,whole+1);
  const perspective = options.local && options.selected>=0 ? state.positions[options.selected] : null;
  const margin = perspective ? 6 : 29;
  const s = (size-margin*2)/(perspective?7:n);
  const oy = perspective ? perspective[0]-3 : 0;
  const ox = perspective ? perspective[1]-3 : 0;
  const count = perspective ? 7 : n;
  const xOf = x=>margin+(x-ox)*s;
  const yOf = y=>margin+(y-oy)*s;
  const board = boardAt(data,whole);
  const shift=data.events.findLast(e=>e.kind==="shift" && e.tick<=tick && tick-e.tick<4);
  const night=data.events.findLast(e=>e.kind==="night" && e.tick<=tick && tick-e.tick<4);
  const recent=data.events.filter(e=>e.tick<=tick&&tick-e.tick<3&&["patrol_hit","artifact","puzzle","escape","runner_eliminated"].includes(e.kind));
  ctx.fillStyle="#131e17";ctx.fillRect(0,0,size,size);
  ctx.strokeStyle="#627254";ctx.lineWidth=1.5;ctx.strokeRect(margin-5,margin-5,count*s+10,count*s+10);
  ctx.save();
  if(options.shot&&!perspective){
    const {x,y,zoom}=options.shot;
    const slack=1/(2*zoom);
    const center=p=>Math.max(slack,Math.min(1-slack,(p+.5)/n));
    ctx.translate(size/2,size/2);
    ctx.scale(zoom,zoom);
    ctx.translate(-center(x)*size,-center(y)*size);
  }
  ctx.beginPath();ctx.rect(margin,margin,count*s,count*s);ctx.clip();
  for(let y=oy;y<oy+count;y++){
    for(let x=ox;x<ox+count;x++){
      const tile = board[y]?.[x]??0;
      const a=xOf(x), b=yOf(y);
      const tint = Math.floor(noise(y,x)*13);
      ctx.fillStyle=tile===2?`rgb(${68+tint},${96+tint},${59+tint})`:`rgb(${34+tint},${48+tint},${36+tint})`;
      ctx.fillRect(a,b,s+.25,s+.25);
      for(let k=0;k<6;k++)dot(ctx,a+noise(x,y,k)*s,b+noise(y,k,x)*s,s*.014,k%2?"#bac08b29":"#132d1c88");
      const shiftAmount=shift?Math.min(1,(tick-shift.tick)/1.2):1;
      if(tile===0)stone(ctx,a,b,s,x,y,shift&&shift.closed[0]===y&&shift.closed[1]===x?shiftAmount:1);
      if(shift&&shift.opened[0]===y&&shift.opened[1]===x)stone(ctx,a,b,s,x,y,1-shiftAmount);
      if(tile===2){
        for(let k=0;k<4;k++){
          const px=a+(.14+noise(x,k,y)*.7)*s,py=b+(.21+noise(k,y,x)*.65)*s;
          line(ctx,[[px-.07*s,py+.035*s],[px,py-.04*s],[px+.05*s,py+.024*s]],"#c6cc853d",s*.025);
        }
      }
      if(tile>=3)place(ctx,a,b,s,tile===4?"exit":"gate",state.open);
    }
  }
  data.plates.forEach(([y,x])=>place(ctx,xOf(x),yOf(y),s,"plate",state.solved));
  state.artifacts.forEach(([y,x])=>place(ctx,xOf(x),yOf(y),s,"relic",false));
  if(options.heat){
    const max=Math.max(1,...options.heat.values());
    for(const [key,n] of options.heat){
      const [y,x]=key.split(",").map(Number);
      ctx.fillStyle=`rgba(245,187,97,${.13+.75*Math.sqrt(n/max)})`;
      ctx.fillRect(xOf(x),yOf(y),s,s);
    }
  }
  if(options.trails){
    for(let i=0;i<state.positions.length;i++){
      const points=[];
      for(let t=Math.max(0,whole-36);t<=whole;t++){
        const [y,x]=at(data,t).positions[i];
        points.push([xOf(x)+s/2,yOf(y)+s/2]);
      }
      line(ctx,points,COLORS[i]+"88",s*.08);
    }
  }
  if(options.vision && options.selected>=0 && state.positions[options.selected]){
    const [y,x]=state.positions[options.selected];
    const left=xOf(x-3), top=yOf(y-3);
    ctx.beginPath();ctx.rect(0,0,size,size);ctx.rect(left,top,7*s,7*s);
    ctx.fillStyle="#080f0ac2";ctx.fill("evenodd");
    ctx.strokeStyle="#ede4ae";ctx.lineWidth=Math.max(2,s*.038);ctx.strokeRect(left,top,7*s,7*s);
  }
  if(state.night){
    ctx.fillStyle=`rgba(35,33,61,${night?.22+.24*Math.min(1,(tick-night.tick)/2):.46})`;ctx.fillRect(0,0,size,size);
  }
  if(shift || night) {
    const delta=tick-(shift??night).tick;
    ctx.fillStyle=`rgba(35,28,56,${.42*(1-delta/5)})`;ctx.fillRect(0,0,size,size);
    if(shift){
      for(const [cell,color] of [[shift.opened,"#c7f4c0"],[shift.closed,"#e6b8fe"]]){
        const [y,x]=cell;
        ctx.strokeStyle=color;ctx.lineWidth=s*.075;ctx.strokeRect(xOf(x)+3,yOf(y)+3,s-6,s-6);
        ctx.fillStyle=color+"44";ctx.fillRect(xOf(x),yOf(y),s,s);
      }
    }
  }
  const frac=tick-whole;
  const spoken=[];
  const recentSignals=options.speech&&data.rules.communication?
    Array.from({length:Math.min(whole,4)},(_,offset)=>at(data,whole-offset).signals):[];
  if(!options.heat)(state.patrols??[]).forEach(([y,x],i)=>{
    const [a,b]=upcoming.patrols?.[i]??[y,x];
    monster(ctx,xOf(x+(b-x)*frac)+s/2,yOf(y+(a-y)*frac)+s/2,s*.8,
      {direction:b-x,attack:recent.some(e=>e.kind==="patrol_hit"&&e.patrol===i),
       spawn:night&&i>=data.rules.patrols?Math.max(.01,Math.min(1,tick-night.tick)):1});
  });
  const pose=state.positions.map(([y,x],i)=>{
    const [ny,nx]=upcoming.positions[i];
    return [y+(ny-y)*frac,x+(nx-x)*frac];
  });
  if(!options.heat)state.positions.forEach(([y,x],i)=>{
    if(state.escaped[i]||state.eliminated?.[i])return;
    const [ny,nx]=upcoming.positions[i];
    const overlap=Math.max(0,...pose.map(([a,b],j)=>i===j||state.escaped[j]||state.eliminated?.[j]?0:
      1-Math.hypot(a-pose[i][0],b-pose[i][1])));
    const dx=overlap*(i%2-.5)*s*.42;
    const dy=overlap*(Math.floor(i/2)-.5)*s*.4;
    const px=xOf(x+(nx-x)*frac)+s/2+dx, py=yOf(y+(ny-y)*frac)+s*.52+dy;
    const spriteSize=s*(.87-.28*overlap);
    const hit=recent.find(e=>e.kind==="patrol_hit"&&e.runner===i);
    const previous=at(data,Math.max(0,whole-1)).positions[i];
    const direction=nx-x||x-previous[1];
    cat(ctx,px,py,spriteSize,COLORS[i],i,i===options.selected,
      {phase:tick*6+i,walk:ny!==y||nx!==x,direction,stagger:state.stagger?.[i],impact:hit?(tick-hit.tick)/3:0});
    const signal=recentSignals.find(signals=>signals[i])?.[i];
    if(signal)spoken.push({x:px,y:py-spriteSize*.41,signal,id:i});
  });
  if(!options.local&&!options.heat)for(const event of recent){
    const p=event.cell??(event.runner!=null?state.positions[event.runner]:null);
    if(!p||event.kind==="patrol_hit")continue;
    const beat=(tick-event.tick)/3;
    ctx.beginPath();ctx.arc(xOf(p[1])+s/2,yOf(p[0])+s/2,s*(.24+.53*beat),0,TAU);
    ctx.strokeStyle=event.kind==="runner_eliminated"?`rgba(228,131,133,${1-beat})`:`rgba(244,213,137,${1-beat})`;
    ctx.lineWidth=3;ctx.stroke();
  }
  const detour=options.replans?.findLast(e=>e.kind==="replan"&&e.cell&&e.tick<=tick&&tick-e.tick<3);
  if(detour&&!options.local&&!options.heat){
    const [y,x]=detour.cell,{runner}=detour;
    const [py,px]=pose[runner];
    ctx.save();
    ctx.setLineDash([s*.16,s*.09]);
    line(ctx,[[xOf(px)+s/2,yOf(py)+s/2],[xOf(x)+s/2,yOf(y)+s/2]],COLORS[runner],3);
    ctx.restore();
    ctx.strokeStyle=COLORS[runner];
    ctx.lineWidth=4;
    ctx.strokeRect(xOf(x)+3,yOf(y)+3,s-6,s-6);
  }
  if(spoken.length)speechBubbles(ctx,spoken,data,margin,margin,margin+count*s,margin+count*s);
  ctx.restore();
}


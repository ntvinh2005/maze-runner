import {at,boardAt,COLORS,NAMES} from "./replay.mjs";
import {cat,monster} from "./paint.mjs";

const directions = [[0,0],[-1,0],[1,0],[0,1],[0,-1]];

export function follow(canvas,data,tick,id){
  const whole=Math.floor(tick), fraction=tick-whole;
  const state=at(data,whole), next=at(data,whole+1);
  const board=boardAt(data,whole);
  const [y,x]=state.positions[id], [ny,nx]=next.positions[id];
  let heading=[ny-y,nx-x];
  for(let t=whole;heading.every(value=>!value)&&t>0;t--){
    const [previousY,previousX]=at(data,t-1).positions[id];
    const [currentY,currentX]=at(data,t).positions[id];
    heading=[currentY-previousY,currentX-previousX];
  }
  if(heading.every(value=>!value))heading=directions[data.frames[whole]?.move[id]]??directions[1];
  if(heading.every(value=>!value))heading=directions[1];
  const [dy,dx]=heading;
  const eyeY=y+.5+(ny-y)*fraction, eyeX=x+.5+(nx-x)*fraction;
  const ctx=canvas.getContext("2d"), width=canvas.width, height=canvas.height;
  const horizon=height*.47, focal=width*.63, stride=4;
  const night=state.night??data.events.some(e=>e.kind==="night"&&whole>=e.tick&&whole-e.tick<5);
  const sky=ctx.createLinearGradient(0,0,0,height);
  sky.addColorStop(0,night?"#151425":"#28382d");
  sky.addColorStop(.47,"#514b40");
  sky.addColorStop(1,"#17221a");
  ctx.fillStyle=sky;ctx.fillRect(0,0,width,height);
  const depth=[];
  for(let col=0;col<width;col+=stride){
    const lateral=(col-width/2)/focal;
    const rayY=dy+dx*lateral, rayX=dx-dy*lateral;
    let distance=.04,row,column,tile;
    while(distance<18){
      row=Math.floor(eyeY+rayY*distance);
      column=Math.floor(eyeX+rayX*distance);
      tile=board[row]?.[column]??0;
      if(!tile || (tile>=3&&!state.open))break;
      distance+=.045;
    }
    depth.push(distance);
    const shade=Math.max(18,103/(1+distance*.4))+((row+column)%2)*10;
    const top=horizon-focal*1.3/distance, bottom=horizon+focal*.43/distance;
    ctx.fillStyle=tile>=3?`rgb(${shade+24},${shade+8},${shade-8})`:
      `rgb(${shade*.87},${shade*(night?.84:1.04)},${shade*(night?1.14:.89)})`;
    ctx.fillRect(col,top,stride,bottom-top);
    ctx.fillStyle="#151e1888";
    for(let row=1;row<=4;row++)ctx.fillRect(col,top+row*(bottom-top)/5,stride,Math.max(1,3/distance));
  }
  const sprites=[
    ...state.positions.flatMap(([sy,sx],i)=>i===id||state.escaped[i]||state.eliminated?.[i]?[]:
      [{sy:sy+(next.positions[i][0]-sy)*fraction,sx:sx+(next.positions[i][1]-sx)*fraction,i,type:"runner"}]),
    ...(state.patrols??[]).map(([sy,sx],i)=>({sy,sx,i,type:"patrol"})),
    ...state.artifacts.map(([sy,sx])=>({sy,sx,type:"relic"})),
  ].map(sprite=>{
    const ry=sprite.sy+.5-eyeY,rx=sprite.sx+.5-eyeX;
    return {...sprite,z:ry*dy+rx*dx,lateral:ry*dx-rx*dy};
  }).filter(sprite=>sprite.z>.16).sort((a,b)=>b.z-a.z);
  for(const sprite of sprites){
    const screenX=width/2+sprite.lateral*focal/sprite.z;
    const screenY=horizon+focal*.25/sprite.z;
    const size=Math.min(width*.85,focal*.46/sprite.z);
    ctx.save();
    ctx.beginPath();
    for(let col=Math.max(0,Math.floor((screenX-size)/stride)*stride);col<Math.min(width,screenX+size);col+=stride){
      if(sprite.z<depth[col/stride])ctx.rect(col,0,stride,height);
    }
    ctx.clip();
    if(sprite.type==="runner")cat(ctx,screenX,screenY,size,COLORS[sprite.i],sprite.i);
    else if(sprite.type==="patrol")monster(ctx,screenX,screenY,size*1.35);
    else{
      ctx.fillStyle="#dfb366";
      ctx.beginPath();ctx.moveTo(screenX,screenY-size*.4);ctx.lineTo(screenX+size*.18,screenY);
      ctx.lineTo(screenX,screenY+size*.4);ctx.lineTo(screenX-size*.18,screenY);ctx.fill();
    }
    ctx.restore();
  }
  const vignette=ctx.createRadialGradient(width/2,horizon,width*.16,width/2,horizon,width*.66);
  vignette.addColorStop(0,"#0000");vignette.addColorStop(1,"#070c09dd");
  ctx.fillStyle=vignette;ctx.fillRect(0,0,width,height);
  ctx.fillStyle="#eee5cc";ctx.font=`bold ${width*.019}px Consolas`;
  ctx.fillText(`${NAMES[id].toUpperCase()} / ${state.escaped[id]?"ESCAPED":state.eliminated?.[id]?"CAUGHT":state.stagger?.[id]?"STAGGERED":"RUNNER VIEW"}`,width*.04,height*.94);
}


import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {COLORS,at} from "./replay.mjs";
import {community,concrete,creature,keyDevice,marking,mat,mesh,panel,random,runner,settlement,unit,wallHeight} from "./arena-models.mjs";

const tint = new T.Color();
const dayColors = ["#769082","#aeb5a1","#dce2c9"];
const nightColors = ["#263a4a","#8e9eb1","#90a5c7"];
const clamp = T.MathUtils.clamp;
const lerp = T.MathUtils.lerp;
const point = (p,center,height=0)=>new T.Vector3(p[1]-center,height,p[0]-center);
const cellId = p=>p.join(",");
const same = (a,b)=>a?.[0]===b?.[0]&&a?.[1]===b?.[1];

function batches(root,geo,material,items,shadow=true){
  if(!items.length)return null;
  const list=new T.InstancedMesh(geo,material,items.length);
  const dummy=new T.Object3D();
  items.forEach(({x,y,z,sx,sy,sz,angle=0,color},i)=>{
    dummy.position.set(x,y,z);dummy.scale.set(sx,sy,sz);dummy.rotation.set(0,angle,0);dummy.updateMatrix();
    list.setMatrixAt(i,dummy.matrix);
    if(color)list.setColorAt(i,tint.set(color));
  });
  list.castShadow=shadow;list.receiveShadow=true;root.add(list);
  return list;
}

function floorTexture(replay){
  const n=replay.rules.size;
  const canvas=document.createElement("canvas");const step=32;
  canvas.width=canvas.height=n*step;
  const ctx=canvas.getContext("2d");
  const noise=random((replay.seed??9)^477);
  const zones=replay.layout?.zones;
  const dark=new T.Color("#61745b"),grass=new T.Color("#859c65"),stone=new T.Color("#88816d");
  const c=(n-1)/2;
  for(let y=0;y<n;y++) for(let x=0;x<n;x++){
    const zone=zones?.[y][x],glade=zone===0||!zones&&replay.board[y][x]===2;
    if(zone===255)continue;
    const base=tint.copy(glade?grass:replay.board[y][x]&&zone!==255?stone:dark)
      .multiplyScalar(.82+noise()*.28);
    ctx.fillStyle=base.getStyle();ctx.fillRect(x*step,y*step,step+1,step+1);
    if(glade && (x===c||y===c)){
      ctx.fillStyle="#afa18468";ctx.fillRect(x*step+(x===c?11:0),y*step+(y===c?10:0),x===c?12:step,y===c?12:step);
    }
    if(replay.board[y][x]&&!glade){
      ctx.strokeStyle="#45473961";ctx.lineWidth=1;ctx.strokeRect(x*step+.4,y*step+.4,step-1,step-1);
      ctx.fillStyle="#584e3a90";ctx.fillRect(x*step+13,y*step+17,7,1);
    }
    for(let i=0;i<28;i++){
      ctx.fillStyle=noise()>.5?"#c6c59a42":"#37483563";
      const w=1+noise()*3;
      ctx.fillRect(x*step+noise()*step,y*step+noise()*step,w,w*.65);
    }
  }
  const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;texture.anisotropy=4;
  return texture;
}

export class Scene {
  constructor(container,replay,quality){
    this.replay=replay;this.container=container;this.quality=quality;
    this.center=(replay.rules.size-1)/2;
    this.v4=replay.schema>=4;
    this.radius=replay.layout?.radius??this.center;
    this.world=new T.Scene();
    this.world.background=new T.Color(dayColors[0]);
    this.world.fog=new T.FogExp2(dayColors[0],.027);
    this.renderer=new T.WebGLRenderer({antialias:quality!=="low",powerPreference:"high-performance"});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,quality==="high"?1.6:quality==="low"?.72:1));
    this.renderer.shadowMap.enabled=quality!=="low";
    this.renderer.shadowMap.type=T.PCFShadowMap;
    this.renderer.toneMapping=T.ACESFilmicToneMapping;this.renderer.toneMappingExposure=1.22;
    container.replaceChildren(this.renderer.domElement);
    this.camera=new T.PerspectiveCamera(43,1,.055,125);
    this.orbit=new OrbitControls(this.camera,this.renderer.domElement);
    this.orbit.enableDamping=true;this.orbit.minDistance=3;this.orbit.maxDistance=75;
    this.orbit.maxPolarAngle=Math.PI/2-.07;
    this.ortho=new T.OrthographicCamera(-18,18,18,-18,.2,130);
    this.ortho.position.set(0,45,.001);this.ortho.up.set(0,0,-1);this.ortho.lookAt(0,0,0);
    this.orbit.target.set(0,0,0);
    this.focusLayout();
    this.hemi=new T.HemisphereLight(dayColors[1],"#515443",2.05);
    this.sun=new T.DirectionalLight(dayColors[2],2.55);
    this.sun.position.set(-13,22,-13);
    this.sun.castShadow=quality!=="low";this.sun.shadow.mapSize.setScalar(quality==="high"?2048:1024);
    const scale=this.radius+5, s=this.sun.shadow.camera;
    s.left=s.bottom=-scale;s.right=s.top=scale;s.far=70;
    this.sun.shadow.normalBias=.024;
    this.world.add(this.hemi,this.sun);
    this.concrete=concrete();this.textures=[this.concrete.map];
    this.walls=new T.Group();this.world.add(this.walls);
    this.modules=new Map();this.gates=[];this.legacy={};
    this.creatures=new Map();
    this.shifts=replay.events.filter(e=>e.kind==="shift");
    this.wallWarnings=replay.events.filter(e=>e.kind==="shift_warning");
    this.routeChanges=replay.frames.flatMap((frame,i)=>(frame.strategy?.reroutes??[])
      .filter(event=>event.old_route&&event.new_route).map(event=>({...event,tick:i+1})));
    this.phaseEvents=replay.events.filter(e=>["gates_closed","gates_open"].includes(e.kind));
    const priority={exit_unlocked:10,escape:9,team_escape:9,exposure:9,key_acquired:8,hold:8,
      give_food:8,shift:8,eliminated:8,hit:7,detect:7,pursuit_burst:7,exit_discovered:6,
      key_discovered:6,task_complete:5,speech:4,gates_closed:4,gates_open:4};
    this.cuts=[];
    for(const event of replay.events){
      const value=priority[event.kind];
      if(!value||event.kind==="speech"&&!["TASK_ACCEPT","FOOD_REQUEST","EXIT_FOUND"].includes(event.type))continue;
      const last=this.cuts.at(-1);
      if(last&&event.tick-last.tick<4){
        if(event.tick===last.tick&&value>priority[last.kind])this.cuts[this.cuts.length-1]=event;
        continue;
      }
      if(last&&event.tick-last.tick<7&&value<=priority[last.kind])continue;
      this.cuts.push(event);
    }
    this.bursts=new Map(replay.events.filter(e=>e.kind==="pursuit_burst").map(e=>[e.tick+":"+e.creature,e]));
    this.transitions=replay.events.filter(e=>["escape","hit","patrol_hit","eliminated","runner_eliminated","radio","sprint","hold","warning"].includes(e.kind));
    this.activities=replay.events.filter(e=>["plant","tend","harvest","eat","give_food","pack"].includes(e.kind));
    this.climbs=replay.events.filter(e=>e.kind==="climb");
    this.landings=replay.events.filter(e=>e.kind==="climb_landed");
    this.spawnMarks=replay.events.filter(e=>e.kind==="spawn");
    this.build();
    this.runners=replay.initial.positions.map((_,i)=>runner(this.world,replay.characters?.[i]?.color??COLORS[i]));
    if([52,57,58,581,59,591].includes(replay.schema))for(const cat of this.runners){
      cat.ration=mesh(unit,mat("#d7b27a"),cat.body,.125,.23,-.04,.15,.13,.15,false);
    }
    this.keys=(replay.initial.access_keys??[null]).map(()=>keyDevice(this.world));
    this.frameBoard=null;this.lastMode=null;this.lastTick=null;
    this.size=new ResizeObserver(()=>this.resize());this.size.observe(container);
    this.resize();
  }

  focusLayout(){
    const r=this.radius;
    const fit=Math.max(1,.97/Math.max(.25,this.aspect??1));
    this.camera.position.set(r*.50*fit,r*2.43*fit,r*1.47*fit);
    this.orbit.target.set(0,.0,0);
    this.orbit.update();
  }

  resize(){
    const {clientWidth:w,clientHeight:h}=this.container;
    if(!w||!h)return;
    this.aspect=w/h;this.camera.aspect=this.aspect;this.camera.updateProjectionMatrix();
    const r=(this.radius+3)*Math.max(1,1/this.aspect);
    this.ortho.left=-r*this.aspect;this.ortho.right=r*this.aspect;
    this.ortho.top=r;this.ortho.bottom=-r;this.ortho.updateProjectionMatrix();
    this.renderer.setSize(w,h,false);
    if(!this.lastMode||this.lastMode==="aerial")this.focusLayout();
  }

  build(){
    const {replay:r,radius,center:c,world}=this;
    const n=r.rules.size;
    const rng=random(r.seed??124);
    const tex=floorTexture(r);this.textures.push(tex);
    const floor=new T.Mesh(new T.PlaneGeometry(n,n),new T.MeshStandardMaterial({map:tex,roughness:1,alphaTest:.5}));
    floor.rotation.x=-Math.PI/2;floor.receiveShadow=true;world.add(floor);
    const backdrop=mesh(unit,mat("#627054"),world,0,-.4,0,155,.72,155,false);
    backdrop.receiveShadow=true;
    const modules=new Set(r.layout?.slots.map(cellId)??[]);
    for(const e of this.shifts){modules.add(cellId(e.opened));modules.add(cellId(e.closed));}
    const stone=[],roof=[],ivy=[],plinth=[];
    const greens=["#3b5234","#566748","#647958","#4a6342"];
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const xw=x-c,zw=y-c,zone=r.layout?.zones[y][x],pos=[y,x];
      if(zone===255||this.v4&&Math.hypot(xw,zw)>radius-.36&&!r.board[y][x])continue;
      if(modules.has(cellId(pos))){
        const item=mesh(unit,this.concrete,this.walls,xw,wallHeight/2,zw,.958,wallHeight,.958);
        this.modules.set(cellId(pos),{item,pos});
        mesh(unit,mat("#535e54"),world,xw,.012,zw,.92,.025,.91,false);
      }else if(!r.board[y][x]){
        const color=tint.setHSL(.116+rng()*.060,.07+rng()*.12,.65+rng()*.27).getStyle();
        stone.push({x:xw,y:.5,z:zw,sx:.98,sy:1,sz:.98,color});
        roof.push({x:xw,y:1.006,z:zw,sx:.97,sy:.014,sz:.97,color:rng()<.17?"#74775d":"#999889"});
        if(rng()<.52&&this.quality!=="low"){
          for(const [dy,dx] of [[1,0],[-1,0],[0,1],[0,-1]]){
            if(!r.board[y+dy]?.[x+dx])continue;
            for(let j=0;j<5;j++){
              const a=(j*.153+rng()*.11)-.35;
              const b=.52*(.72+rng()*.24);
              ivy.push({x:xw+dx*b+(dx?0:a),y:.69+rng()*.29,z:zw+dy*b+(dy?0:a),
                        sx:dx?.093:.107,sy:.035+rng()*.11,sz:dy?.093:.107,
                        color:greens[j%4],angle:Math.PI*rng()});
            }
          }
        }
      }
      if(zone===2&&r.board[y][x]&&rng()>.65){
        plinth.push({x:xw,y:.023,z:zw,sx:.54,sy:.04,sz:.42,color:"#5c6258"});
      }
    }
    this.blocks=new T.Group();this.walls.add(this.blocks);
    batches(this.blocks,unit,this.concrete,stone);
    batches(this.blocks,unit,mat("#acaa94"),roof);
    batches(this.blocks,new T.IcosahedronGeometry(1,0),mat("#99a385"),ivy,false);
    const ivyWalls=[];
    for(const [a,wall,b] of r.layout?.climbs??[]){
      const dirX=a[1]===b[1]?0:1;
      for(const sign of [-1,1])for(let j=0;j<9;j++){
        const offset=Math.sin(j*1.7)*.17;
        ivyWalls.push({x:wall[1]-c+(dirX?sign*.502:offset),z:wall[0]-c+(dirX?offset:sign*.502),
                       y:.075+j*.105,sx:.12,sy:.093,sz:.11,color:greens[j%4]});
      }
    }
    batches(this.blocks,new T.IcosahedronGeometry(1,0),mat("#9eb776"),ivyWalls,false);
    batches(world,unit,mat("#666d5e"),plinth,false);
    if(this.v4){
      const rim=[],cap=[],posts=[];
      const segments=144;
      const ringRadius=radius+.66;
      for(let i=0;i<segments;i++){
        const a=(i+.5)*Math.PI*2/segments;
        const x=Math.sin(a)*ringRadius,z=Math.cos(a)*ringRadius;
        const width=ringRadius*Math.tan(Math.PI/segments)*2;
        rim.push({x,y:2.67,z,sx:width*1.05,sy:5.34,sz:.61,angle:a,
                  color:i%7===0?"#b9b29b":"#9a9b8a"});
        cap.push({x,y:5.37,z,sx:width*1.05,sy:.13,sz:.68,angle:a,color:"#929386"});
        if(i%6===0)posts.push({x:x*1.025,y:2.85,z:z*1.025,sx:.29,sy:5.7,sz:.83,angle:a,color:"#898a7d"});
      }
      this.rim=new T.Group();world.add(this.rim);
      batches(this.rim,unit,this.concrete,rim);
      batches(this.rim,unit,mat("#999887"),cap);
      batches(this.rim,unit,this.concrete,posts);
      for(let i=0;i<8;i++){
        const a=i*Math.PI/4,markR=radius+.66;
        const plaque=marking(String(i+1).padStart(2,"0"),this.rim,Math.sin(a)*markR,5.448,-Math.cos(a)*markR,1.28);
        plaque.rotation.y=-a;
      }
      for(const [a,b] of r.layout.gates){
        const x=(a[1]+b[1])/2-c,z=(a[0]+b[0])/2-c;
        this.gates.push(panel(world,this.concrete,x,z,a[0]===b[0]?Math.PI/2:0));
      }
      const dustCount=32*this.gates.length;
      const dustGeo=new T.BufferGeometry();
      dustGeo.setAttribute("position",new T.BufferAttribute(new Float32Array(dustCount*3),3));
      this.dust=new T.Points(dustGeo,new T.PointsMaterial({color:"#bcad88",size:.036,transparent:true,depthWrite:false}));
      this.dust.frustumCulled=false;this.dust.visible=false;world.add(this.dust);
      const exit=r.layout.exit;
      const dirs=[[0,1],[1,0],[0,-1],[-1,0]];
      const available=dirs.find(([y,x])=>r.board[exit[0]+y]?.[exit[1]+x]);
      const [dy,dx]=available??[0,1];
      const e=point(exit,c);
      const gate=panel(world,this.concrete,e.x-dx*.43,e.z-dy*.43,Math.atan2(dx,dy),"exit");
      this.exit=gate;
      mesh(unit,mat("#323934"),gate.group,0,2.79,0,.99,.37,.29);
      mesh(unit,mat("#17201f"),gate.group,0,1.32,-.20,.77,2.46,.05);
      gate.gate.scale.set(.81,2.42,.33);gate.gate.position.y=1.21;
      this.exitLight=new T.MeshStandardMaterial({color:"#c3a47f",emissive:"#ad774b",emissiveIntensity:.8});
      mesh(unit,this.exitLight,gate.group,0,2.75,.175,.5,.045,.042,false);
      for(const x of [-.32,.32])mesh(unit,mat("#7a9483"),gate.group,x,.08,.08,.028,.036,.43,false);
      mesh(unit,mat("#8a8a71"),gate.group,.43,.83,.14,.11,.21,.10);
      mesh(unit,this.exitLight,gate.group,.429,.846,.207,.067,.055,.018,false);
      const sign=marking("ACCESS",gate.group,0,.85,.171,.46);
      sign.rotation.x=Math.PI/2;
      const service=mesh(unit,mat("#373d36"),world,e.x-dx*.19,.004,e.z-dy*.19,.79,.01,.76,false);
      service.receiveShadow=true;
    }else if(r.gate){
      const g=point(r.gate,c);
      this.exit=panel(world,this.concrete,g.x,g.z,r.gate[1]===0||r.gate[1]===n-1?Math.PI/2:0,"exit");
      for(const p of r.initial.artifacts??[]){
        const marker=keyDevice(world);const at=point(p,c);marker.position.copy(at);
        this.legacy[cellId(p)]=marker;
      }
      for(const p of r.plates??[]){
        const at=point(p,c);mesh(unit,mat("#ba9b62"),world,at.x,.013,at.z,.49,.026,.49);
      }
    }
    if(this.v4&&r.layout.glade>=2)this.camp=settlement(world,this.quality,![52,57,58,581,59,591].includes(r.schema));
    if([52,57,58,581,59,591].includes(r.schema))this.plots=community(world,r.layout,c);
    if(r.rules.shared_board){
      mesh(unit,mat("#765d44"),world,.24,.38,.34,.08,.76,.07);
      mesh(unit,mat("#37595b"),world,.02,.57,.34,.55,.38,.06);
      mesh(unit,mat("#a7b89c"),world,.02,.59,.302,.38,.23,.02);
    }
    this.traceMat=new T.MeshBasicMaterial({color:"#b5b5de",wireframe:true,transparent:true,opacity:.8});
    this.trace=mesh(unit,this.traceMat,world,0,0,0,1.025,wallHeight+0.045,1.025,false);
    this.trace.visible=false;
    const warningMaterial=new T.MeshBasicMaterial({color:"#e0ad60",wireframe:true,transparent:true,opacity:.76});
    this.moduleWarnings=Array.from({length:this.wallWarnings.length?6:0},()=>
      mesh(unit,warningMaterial,world,0,0,0,1.04,1,1.04,false));
    this.routeLines=this.routeChanges.length?["#e0ad60","#b1e2c5"].map(color=>{
      const geometry=new T.BufferGeometry();
      geometry.setAttribute("position",new T.BufferAttribute(new Float32Array(25*3),3));
      const line=new T.Line(geometry,new T.LineBasicMaterial({color,depthTest:false,transparent:true,opacity:.9}));
      line.visible=false;line.frustumCulled=false;world.add(line);
      return line;
    }):[];
  }

  creatureAt(id){
    if(!this.creatures.has(id))this.creatures.set(id,creature(this.world));
    return this.creatures.get(id);
  }

  occupiedBoard(t){
    const marks=this.shifts.filter(e=>e.tick<=t);
    const board=this.replay.board.map(row=>row.slice());
    for(const e of marks){board[e.opened[0]][e.opened[1]]=1;board[e.closed[0]][e.closed[1]]=0;}
    return board;
  }

  cameraClear(from,to,board,state){
    const target=to.clone();
    const r=this.replay;
    for(let i=1;i<=36;i++){
      const p=from.clone().lerp(to,i/36);
      const gy=Math.round(p.z+this.center),gx=Math.round(p.x+this.center);
      const closedGate=state.gates&&r.layout?.gates.some(([a,b])=>Math.abs(p.z+this.center-(a[0]+b[0])*.5)<.16
                                                              &&Math.abs(p.x+this.center-(a[1]+b[1])*.5)<.16);
      if(p.y<wallHeight+.14&&(!board[gy]?.[gx]||closedGate)){
        target.copy(from).lerp(to,Math.max(.015,(i-3)/36));break;
      }
    }
    return target;
  }

  draw(t,mode,observer,cut,time){
    const r=this.replay, n=r.frames.length;
    const a=at(r,t),b=at(r,Math.min(n,Math.floor(t)+1));
    const blend=t-Math.floor(t);
    const delta=this.lastTime===undefined?1/60:Math.min(.12,(time-this.lastTime)/1000);
    const seek=this.lastTick===null||Math.abs(t-this.lastTick)>1.2;
    this.lastTime=time;this.lastTick=t;
    const change=this.lastMode!==mode;
    this.lastMode=mode;
    const aerial=mode==="aerial"||mode==="admin";
    this.orbit.enabled=mode==="aerial";
    if(mode==="aerial"&&change)this.focusLayout();
    const lowered=(cut||mode==="admin")&&aerial;
    const height=lowered?.75:wallHeight;
    this.blocks.scale.y=height;
    if(this.rim)this.rim.scale.y=lowered?.31:1;
    const recent=this.shifts.findLast(e=>e.tick<=t);
    this.frameBoard=this.occupiedBoard(t);
    const animating=new Map();
    for(const shift of this.shifts){
      if(shift.tick<=t&&t-shift.tick<1.05){
        animating.set(cellId(shift.opened),shift.tick);
        animating.set(cellId(shift.closed),shift.tick);
      }
    }
    const warning=this.wallWarnings.findLast(e=>e.tick<=t&&t<e.execute);
    const marked=warning&&(mode==="admin"||mode==="director")?warning.swaps.flat():[];
    const reroute=mode==="admin"?this.routeChanges.findLast(e=>e.tick<=t&&t-e.tick<8):null;
    for(const [i,line] of this.routeLines.entries()){
      const cells=reroute?.[i===0?"old_route":"new_route"];
      line.visible=Boolean(cells?.length>1);
      if(line.visible){
        const buffer=line.geometry.attributes.position;
        cells.forEach(([y,x],j)=>buffer.setXYZ(j,x-this.center,.10+i*.02,y-this.center));
        buffer.needsUpdate=true;
        line.geometry.setDrawRange(0,cells.length);
      }
    }
    for(const [i,item] of this.moduleWarnings.entries()){
      item.visible=i<marked.length;
      if(item.visible){
        item.position.copy(point(marked[i],this.center,height*.5));
        item.scale.y=height;
      }
    }
    for(const {item,pos} of this.modules.values()){
      const closed=!this.frameBoard[pos[0]][pos[1]];
      const moving=animating.get(cellId(pos));
      const progress=moving===undefined?1:T.MathUtils.smootherstep(t-moving,0,1.05);
      const fraction=closed?progress:1-progress;
      item.visible=fraction>.02;
      item.scale.y=height*fraction;
      item.position.y=height*fraction*.5;
    }
    const phase=this.phaseEvents.findLast(e=>e.tick<=t);
    const gateProgress=phase?T.MathUtils.smootherstep(t-phase.tick,0,.85):1;
    for(const {gate} of this.gates){
      const fraction=a.gates?gateProgress:1-gateProgress;
      gate.scale.y=height*fraction;
      gate.position.y=height*fraction*.5;
      gate.visible=fraction>.02;
    }
    if(this.dust){
      const age=phase?.kind==="gates_closed"?t-phase.tick:10;
      this.dust.visible=age>=0&&age<2.1&&this.quality!=="low";
      if(this.dust.visible){
        const p=this.dust.geometry.attributes.position;
        this.dust.material.opacity=.52*(1-age/2.1);
        for(let j=0;j<p.count;j++){
          const origin=this.gates[Math.floor(j/32)].group.position;
          p.setXYZ(j,origin.x+Math.sin(j*2.4)*(age+.4)*.37,
                   .08+Math.abs(Math.sin(j*7.4))*age*.43,origin.z+Math.cos(j*2.4)*(age+.4)*.37);
        }
        p.needsUpdate=true;
      }
    }
    if(this.exit){
      this.exit.gate.visible=!a.open;
      this.exitLight?.emissive.set(a.open?"#89bca0":"#ad774b");
    }
    for(const [p,marker] of Object.entries(this.legacy))marker.visible=!!a.artifacts?.some(q=>cellId(q)===p);
    const accessKeys=a.access_keys??[{cell:a.key,carrier:a.carrier}];
    this.keys.forEach((marker,i)=>{
      const cell=accessKeys[i]?.cell;
      marker.visible=!!cell&&(!a.access_keys||!a.open);
      if(cell)marker.position.copy(point(cell,this.center));
    });
    const animate=time/1000;
    this.plots?.forEach((leaves,i)=>{
      const crop=a.crops[i], fraction=clamp(crop.age/r.rules.growth,.12,1);
      for(const leaf of leaves){
        leaf.visible=["planted","growing","ready"].includes(crop.status);
        leaf.position.y=.045+.12*fraction;
        leaf.scale.set(.11*fraction,.15*fraction,.10*fraction);
        leaf.material=mat(crop.status==="ready"?"#93ab64":"#617a45");
      }
    });
    for(const [i,cat] of this.runners.entries()){
      const p=a.positions[i], q=b.positions[i], prev=at(r,Math.max(0,t-1)).positions[i];
      const from=point(p,this.center),to=point(q,this.center);
      const move=!same(p,q);
      const heading=move?to.clone().sub(from):from.clone().sub(point(prev,this.center));
      if(heading.lengthSq()>.01)cat.yaw=Math.atan2(heading.x,heading.z);
      cat.root.position.copy(from.lerp(to,blend));
      const climb=this.climbs.findLast(e=>e.runner===i&&e.tick<=t&&t<e.end);
      if(climb&&this.landings.some(e=>e.runner===i&&e.tick===climb.end)){
        const progress=(t-climb.tick)/(climb.end-climb.tick);
        const climbHeight=wallHeight+.2;
        const start=point(climb.cell,this.center);
        const end=point(climb.landing,this.center);
        const across=clamp((progress-.32)/.36,0,1);
        cat.root.position.copy(start.lerp(end,across));
        cat.root.position.y=climbHeight*clamp(Math.min(progress,1-progress)/.30,0,1);
        cat.yaw=Math.atan2(climb.landing[1]-climb.cell[1],climb.landing[0]-climb.cell[0]);
      }
      const concurrent=a.positions.map((p2,j)=>same(p2,p)?j:-1).filter(j=>j>=0);
      const spread=concurrent.length>1?.13:0;
      if(spread){
        cat.root.position.x+=Math.cos(i*1.57)*spread;
        cat.root.position.z+=Math.sin(i*1.57)*spread;
      }
      const angle=Math.atan2(Math.sin(cat.yaw-cat.body.rotation.y),Math.cos(cat.yaw-cat.body.rotation.y));
      cat.body.rotation.y+=angle*(seek?1:1-Math.exp(-delta*14));
      const event=this.transitions.findLast(e=>e.runner===i&&e.tick<=t&&t-e.tick<2);
      const alive=(a.health?.[i]??2)>0;
      const escape=a.escaped[i];
      cat.root.visible=(!escape&&alive)||!!event&&(event.kind==="escape"||event.kind.includes("eliminated"));
      cat.body.visible=!(i===observer&&mode==="first");
      cat.marker.visible=aerial;
      cat.radio.visible=(event?.kind==="radio"||event?.kind==="warning")&&t-event.tick<.8;
      cat.key.visible=accessKeys.some(key=>key.carrier===i)&&!a.open;
      const stride=blend*Math.PI*3+(move?0:animate*2);
      const activeMotion=move||!!climb;
      cat.legs.forEach((leg,j)=>{leg.rotation.x=activeMotion?Math.sin(stride+j*Math.PI*.9)*.46:0;});
      cat.tail.rotation.y=Math.sin(animate*4+i)*.28;
      cat.head.rotation.y=move?0:Math.sin(animate*1.25+i)*.19;
      cat.body.position.y=move?Math.abs(Math.sin(stride))*.035:Math.sin(animate*3+i)*.008;
      cat.body.rotation.z=!alive?1.36:(event?.kind==="hit"||event?.kind==="patrol_hit")?Math.sin((t-event.tick)*10)*.26:0;
      cat.body.rotation.x=event?.kind==="hold"?.3: event?.kind==="sprint"?.18:0;
      if(a.activity){
        const activity=a.activity[i];
        const work=this.activities.findLast(e=>e.runner===i&&e.tick<=t&&t-e.tick<1);
        cat.ration.visible=!!a.ration[i]||work?.kind==="eat"||work?.kind==="give_food";
        if(alive&&!move&&!climb){
          if(activity==="sleep"){
            cat.body.rotation.z=1.31;cat.body.position.y=-.056;
          }else if(activity==="rest"||a.exhausted[i]){
            cat.body.rotation.x=.27;cat.body.position.y=-.06;
          }else if(work){
            cat.body.rotation.x=.18+.17*Math.sin(5*animate);
            cat.legs[0].rotation.x=.47*Math.sin(8*animate);
          }
        }
      }
      cat.body.scale.setScalar(escape?clamp(1-(t-(event?.tick??t))*1.1,0,1):1);
    }
    for(const {root} of this.creatures.values())root.visible=false;
    const beasts=a.creatures??(a.patrols??[]).map((pos,id)=>({pos,id,state:"patrol"}));
    const next=b.creatures??(b.patrols??[]).map((pos,id)=>({pos,id}));
    for(const entry of beasts){
      const beast=this.creatureAt(entry.id);
      const p=point(entry.pos,this.center),q=point(next.find(x=>x.id===entry.id)?.pos??entry.pos,this.center);
      const move=p.distanceToSquared(q)>.01;
      const burst=this.bursts.get((Math.floor(t)+1)+":"+entry.id);
      const middle=burst&&!same(entry.pos,burst.cell)?point(burst.cell,this.center):null;
      const origin=middle&&blend>=.5?middle:p;
      const destination=middle&&blend<.5?middle:q;
      const progress=middle?(blend<.5?blend*2:(blend-.5)*2):blend;
      if(move)beast.root.rotation.y=Math.atan2(destination.x-origin.x,destination.z-origin.z);
      else if((entry.state==="detect"||entry.state==="chase")&&entry.target!==null){
        const aim=point(a.positions[entry.target],this.center).sub(p);
        if(aim.lengthSq()>.01)beast.root.rotation.y=Math.atan2(aim.x,aim.z);
      }
      beast.root.position.copy(origin.lerp(destination,progress));
      beast.root.visible=true;
      const arrival=this.spawnMarks.findLast(e=>e.creature===entry.id&&e.tick<=t);
      beast.root.scale.setScalar(arrival?.tick===undefined?1:lerp(.60,1,clamp((t-arrival.tick)*1.6,0,1)));
      beast.eyes.emissiveIntensity=entry.state==="chase"||entry.state==="detect"?2.75:.95;
      if(a.held?.[entry.id])beast.eyes.emissiveIntensity=.35;
      beast.legs.forEach((leg,i)=>{leg.rotation.x=move?Math.sin(blend*12+i*1.9)*.37:Math.sin(animate*2+i)*.045;});
    }
    const nightFactor=a.night?1:0;
    this.lightFactor=seek?nightFactor:lerp(this.lightFactor??nightFactor,nightFactor,1-Math.exp(-delta*3.5));
    const night=this.lightFactor;
    this.world.background.set(dayColors[0]).lerp(new T.Color(nightColors[0]),night);
    this.world.fog.color.copy(this.world.background);
    this.world.fog.density=aerial?lerp(.004,.012,night):lerp(.032,.061,night);
    this.hemi.color.set(dayColors[1]).lerp(new T.Color(nightColors[1]),night);
    this.hemi.intensity=lerp(2.30,1.5,night);
    this.sun.color.set(dayColors[2]).lerp(new T.Color(nightColors[2]),night);
    this.sun.intensity=lerp(2.58,1.2,night);
    if(this.camp){
      this.camp.flame.scale.y=.26+Math.sin(animate*8)*.05;
      this.camp.lamp.intensity=this.quality==="low"?0:lerp(.6,3.8,night);
    }
    const focus=mode==="director"?this.cuts.findLast(e=>e.tick<=t&&t-e.tick<9):null;
    const directedRunner=["detect","patrol_hit","hold"].includes(focus?.kind);
    const focusedBeast=directedRunner?this.creatures.get(focus.creature??focus.patrol)?.root:null;
    const target=directedRunner?null:focus?.closed??focus?.cell;
    this.trace.visible=(mode==="admin"||mode==="director")&&!!recent&&t-recent.tick<=3.3;
    if(this.trace.visible){
      this.trace.position.copy(point(recent.closed,this.center,height*.50));
      this.trace.scale.y=height;
      this.traceMat.opacity=.44+.27*Math.sin(animate*7)**2;
    }
    if((mode==="farm"||mode==="shelter")&&[52,57,58,581,59,591].includes(r.schema)){
      const tile=mode==="farm"?(r.layout.farm[1]??r.layout.store):
        a.activity?.[observer]==="sleep"?a.positions[observer]:r.layout.beds[0];
      const target=point(tile,this.center,.08);
      const offset=mode==="farm"?new T.Vector3(-2.45,2.1,1.6):
        new T.Vector3(-Math.sign(target.x)*1.65,2.1,-Math.sign(target.z)*1.6);
      const from=target.clone().add(offset);
      this.camera.position.lerp(from,change||seek?1:1-Math.exp(-delta*8));
      this.camera.lookAt(target);
    }else if(mode==="glade"||focus?.kind==="gates_closed"){
      const side=r.layout?.glade??1;
      const crewShot=r.schema===5&&t<4;
      const position=crewShot?new T.Vector3(side*.95,3.65,side*1.25):new T.Vector3(side*.87,.83,side*.81);
      this.camera.position.lerp(position,change||seek?1:1-Math.exp(-delta*8));
      if(crewShot)this.camera.lookAt(0,.02,0);
      else this.camera.lookAt(-.2,.9,-side-.32);
    }else if(focusedBeast?.visible){
      const cat=this.runners[focus.runner].root.position;
      const foe=focusedBeast.position;
      const axis=foe.clone().sub(cat);
      if(axis.lengthSq()<.001)axis.set(0,0,1);
      axis.normalize();
      const pivot=cat.clone().add(new T.Vector3(0,.55,0));
      const chaseEye=this.cameraClear(pivot,pivot.clone().addScaledVector(axis,-.74).add(new T.Vector3(0,.43,0)),
                                      this.frameBoard,a);
      const chaseTarget=cat.clone().lerp(foe,.67).add(new T.Vector3(0,.30,0));
      const smoothing=change||seek?1:1-Math.exp(-delta*10);
      this.camera.position.lerp(chaseEye,smoothing);
      this.look=(this.look??chaseTarget.clone()).lerp(chaseTarget,smoothing);
      this.camera.lookAt(this.look);
    }else if(!aerial){
      const i=focus?.runner??observer;
      const cat=this.runners[i]??this.runners[0];
      const f=new T.Vector3(Math.sin(cat.yaw),0,Math.cos(cat.yaw));
      const center=(target?point(target,this.center):cat.root.position.clone()).add(new T.Vector3(0,.37,0));
      const atEvent=!!target&&mode==="director";
      const first=mode==="first";
      const from=cat.root.position.clone().add(new T.Vector3(0,first?.47:.45,0));
      const wanted=atEvent?center.clone().add(new T.Vector3(1.45,5.1,1.75)):
        first?from.clone().addScaledVector(f,.07):from.clone().addScaledVector(f,-1.95).add(new T.Vector3(0,.81,0));
      const clear=atEvent?wanted:this.cameraClear(from,wanted,this.frameBoard,a);
      const smoothing=change||seek?1:1-Math.exp(-delta*7.5);
      this.camera.position.lerp(clear,smoothing);
      const look=atEvent?center:first?from.clone().addScaledVector(f,2.6):center.clone().addScaledVector(f,.38);
      this.look=(this.look??look.clone()).lerp(look,smoothing);
      this.camera.lookAt(this.look);
    }else if(mode==="aerial")this.orbit.update(delta);
    this.activeCamera=mode==="admin"?this.ortho:this.camera;
    this.renderer.render(this.world,this.activeCamera);
  }

  speechAnchor(i){
    const cat=this.runners[i];
    if(!cat?.root.visible||!this.activeCamera)return null;
    const v=cat.root.position.clone().add(new T.Vector3(0,.73,0)).project(this.activeCamera);
    if(v.z<-1||v.z>1||Math.abs(v.x)>1.06||Math.abs(v.y)>1.06)return null;
    return {x:(1+v.x)*50,y:(1-v.y)*50};
  }

  dispose(){
    this.size.disconnect();this.orbit.dispose();
    this.renderer.dispose();this.renderer.forceContextLoss();
    for(const t of this.textures)t.dispose();
    const geometries=new Set(),privateMaterials=new Set();
    this.world.traverse(item=>{
      if(item.geometry&&item.geometry!==unit&&item.geometry.type!=="SphereGeometry"
         &&item.geometry.type!=="CylinderGeometry"&&item.geometry.type!=="ConeGeometry")geometries.add(item.geometry);
      if(item.material&&!item.material.userData.shared)privateMaterials.add(item.material);
      if(item.isInstancedMesh)item.dispose();
    });
    for(const geometry of geometries)geometry.dispose();
    for(const material of privateMaterials){
      if(material.map&&!this.textures.includes(material.map))material.map.dispose();
      material.dispose();
    }
    this.container.replaceChildren();
  }
}

import * as T from "three";

export const wallHeight = 4.35;
export const unit = new T.BoxGeometry(1,1,1);
const sphere = new T.SphereGeometry(1,12,8);
const cone = new T.ConeGeometry(1,1,4);
const cylinder = new T.CylinderGeometry(1,1,1,8);
const materials = new Map();
export function mat(color){
  if(!materials.has(color)){
    const m=new T.MeshStandardMaterial({color,roughness:.86});m.userData.shared=true;materials.set(color,m);
  }
  return materials.get(color);
}
export function mesh(shape,material,parent,x,y,z,sx,sy,sz,shadow=true){
  const m = new T.Mesh(shape,material);
  m.position.set(x,y,z);
  m.scale.set(sx,sy,sz);
  m.castShadow=shadow;
  m.receiveShadow=shadow;
  parent.add(m);
  return m;
}
export function random(seed){
  let state=seed>>>0;
  return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;};
}
export function concrete(){
  const canvas=document.createElement("canvas");
  canvas.width=256;canvas.height=512;
  const c=canvas.getContext("2d");
  const r=random(9887);
  c.fillStyle="#86887a";c.fillRect(0,0,256,512);
  for(let i=0;i<9000;i++){
    const s=1+r()*12;
    c.fillStyle=r()>.48?"#cbc9ae20":"#262c252b";
    c.globalAlpha=.12+r()*.7;c.fillRect(r()*256,r()*512,s,s/2);
  }
  c.globalAlpha=1;
  for(let i=0;i<120;i++){
    const x=r()*256,y=r()*360,w=1+r()*9,h=30+r()*168;
    const gradient=c.createLinearGradient(x,y,x,y+h);
    gradient.addColorStop(0,r()<.34?"#354b2e44":"#333b3b40");gradient.addColorStop(1,"#29372d00");
    c.fillStyle=gradient;c.fillRect(x,y,w,h);
  }
  for(const y of [5,120,255,412,506]){
    c.fillStyle="#31362c9e";c.fillRect(0,y,256,3);c.fillStyle="#d7d7bd70";c.fillRect(0,y+4,256,2);
    for(const x of [28,228]){c.fillStyle="#31372b8f";c.beginPath();c.arc(x,y+16,2.6,0,Math.PI*2);c.fill();}
  }
  for(let i=0;i<22;i++){
    let x=r()*256,y=r()*512;
    c.strokeStyle="#252d2555";c.lineWidth=.6+r();c.beginPath();c.moveTo(x,y);
    for(let j=0;j<4;j++){x+=r()*18-8;y+=r()*13;c.lineTo(x,y);}
    c.stroke();
  }
  const texture=new T.CanvasTexture(canvas);
  texture.colorSpace=T.SRGBColorSpace;
  texture.anisotropy=4;
  return new T.MeshStandardMaterial({map:texture,roughness:.94});
}
export function panel(parent,material,x,z,rot=0,style="glade"){
  const group=new T.Group();
  group.position.set(x,0,z);group.rotation.y=rot;parent.add(group);
  const gate=mesh(unit,material,group,0,wallHeight/2,0,.94,wallHeight,.20);
  mesh(unit,mat("#414b42"),group,-.48,wallHeight/2,0,.07,wallHeight,.32);
  mesh(unit,mat("#414b42"),group,.48,wallHeight/2,0,.07,wallHeight,.32);
  mesh(unit,mat("#565d51"),group,0,wallHeight+.02,0,1.06,.14,.39);
  if(style==="glade"){
    for(const x of [-.3,.3]){
      const item=mesh(unit,mat("#4a5145"),gate,x,0,0,.09,.97,1.32);
      mesh(unit,mat("#baa66c"),item,0,-.25,.52,.52,.014,.1,false);
    }
  }
  return {group,gate};
}
export function runner(parent,color){
  const root=new T.Group(), body=new T.Group();parent.add(root);root.add(body);
  const fur=mat(color), dark=mat("#313831"), sand=mat("#e3c8a5"), leather=mat("#5c4c38");
  mesh(sphere,fur,body,0,.24,-.04,.115,.133,.16);
  mesh(unit,leather,body,0,.275,-.167,.14,.17,.095);
  mesh(unit,mat("#8c7855"),body,0,.345,-.188,.153,.035,.089);
  const head=mesh(sphere,fur,body,0,.401,.042,.132,.109,.111);
  for(const x of [-.092,.092]){
    const ear=mesh(cone,fur,body,x,.512,.035,.061,.124,.061);
    ear.rotation.z=-x*2.4;ear.rotation.y=Math.PI/4;
    mesh(cone,sand,body,x,.512,.061,.039,.073,.028,false);
    mesh(sphere,dark,body,x*.62,.419,.135,.016,.021,.012,false);
  }
  mesh(sphere,sand,body,0,.371,.134,.074,.038,.032);
  mesh(sphere,dark,body,0,.391,.16,.02,.012,.011,false);
  const legs=[];
  for(const z of [-.119,.073]) for(const x of [-.068,.068]){
    const pivot=new T.Group();pivot.position.set(x,.207,z);body.add(pivot);
    mesh(sphere,fur,pivot,0,-.084,0,.037,.095,.041);
    mesh(sphere,dark,pivot,0,-.166,.011,.044,.036,.047);
    legs.push(pivot);
  }
  const tail=new T.Group();tail.position.set(0,.24,-.17);body.add(tail);
  mesh(sphere,fur,tail,.008,.042,-.074,.03,.076,.12).rotation.x=-.65;
  mesh(sphere,dark,tail,.004,.109,-.138,.027,.052,.05);
  const marker=mesh(cylinder,new T.MeshBasicMaterial({color,transparent:true,opacity:.36}),root,0,.018,0,.22,.014,.22,false);
  const radio=mesh(sphere,new T.MeshBasicMaterial({color:"#a0e1cd"}),root,.14,.63,0,.022,.025,.022,false);
  const key=mesh(cylinder,mat("#8da89d"),body,0,.28,.18,.026,.102,.026);
  key.rotation.z=Math.PI/2;
  return {root,body,head,legs,tail,marker,radio,key,yaw:0};
}
export function creature(parent){
  const root=new T.Group();parent.add(root);
  const shell=mat("#2c342e"),legsMat=mat("#1c221e"),accent=mat("#5b6657");
  mesh(sphere,shell,root,0,.31,-.042,.165,.128,.23);
  for(let i=0;i<4;i++){
    const scale=1-i*.10;
    mesh(sphere,accent,root,0,.385-i*.009,-.17+i*.07,.139*scale,.069,.068);
  }
  mesh(sphere,legsMat,root,0,.253,.162,.12,.087,.128);
  const eyes=new T.MeshStandardMaterial({color:"#c89c58",emissive:"#ed9f45",emissiveIntensity:1.0});
  for(const x of [-.064,.064]){
    mesh(sphere,eyes,root,x,.27,.258,.023,.017,.018,false);
    const jaw=mesh(cone,accent,root,x,.19,.225,.034,.141,.032);
    jaw.rotation.x=1.3;
  }
  const legs=[];
  for(const side of [-1,1]) for(let i=0;i<3;i++){
    const pivot=new T.Group();pivot.position.set(side*.10,.29,.12-i*.127);root.add(pivot);
    const arm=mesh(cylinder,shell,pivot,side*.094,.025,0,.041,.222,.043);
    arm.rotation.z=-side*1.25;
    const shank=mesh(cylinder,legsMat,pivot,side*.213,-.102,.03,.027,.267,.028);
    shank.rotation.z=side*.29;
    mesh(sphere,accent,pivot,side*.19,.059,0,.049,.038,.041);
    legs.push(pivot);
  }
  return {root,legs,eyes};
}
export function keyDevice(parent){
  const root=new T.Group();parent.add(root);
  mesh(unit,mat("#49534b"),root,0,.09,0,.26,.18,.24);
  mesh(cylinder,mat("#a8a797"),root,0,.235,0,.076,.27,.076).rotation.z=.55;
  mesh(cylinder,new T.MeshStandardMaterial({color:"#9bc7b8",emissive:"#459989",emissiveIntensity:.8}),
       root,.04,.28,.012,.079,.038,.079).rotation.z=.55;
  return root;
}
export function settlement(parent,quality,decorativeFarm=true){
  const woods=mat("#574936"), roof=mat("#646451"), dirt=mat("#564a38");
  for(const [x,z] of [[-1.7,-1.68],[1.67,1.56]]){
    const hut=new T.Group();hut.position.set(x,0,z);parent.add(hut);
    for(const dx of [-.38,.38]) for(const dz of [-.35,.35]) mesh(unit,woods,hut,dx,.26,dz,.078,.53,.081);
    for(const dx of [-.225,.225]){
      mesh(unit,roof,hut,dx,.59,0,.59,.09,.86).rotation.z=-Math.sign(dx)*.42;
    }
    for(let i=0;i<8;i++) mesh(unit,woods,hut,-.37+i*.106,.2,-.34,.08,.4,.05);
  }
  for(let i=0;i<(decorativeFarm?4:0);i++){
    mesh(unit,dirt,parent,1.15+i*.22,.035,-1.59,.18,.07,.79);
    for(let j=0;j<5;j++) mesh(sphere,mat(j%2?"#5f7346":"#758555"),parent,
      1.15+i*.22,.09,-1.9+j*.15,.075,.064,.071,false);
  }
  for(const [x,z] of [[-1.8,1.62],[1.94,-.57]]){
    mesh(cylinder,woods,parent,x,.49,z,.075,1.02,.071);
    for(let i=0;i<5;i++) mesh(sphere,mat(i%2?"#6b7a47":"#4b643d"),parent,
      x+Math.sin(i*2.4)*.26,.99+(i%3)*.13,z+Math.cos(i*2.4)*.26,.35,.34,.34);
  }
  const boxMat=mat("#686b59");
  mesh(unit,boxMat,parent,-.91,.05,1.49,.76,.10,.70);
  for(let i=0;i<7;i++) mesh(unit,mat("#8b7957"),parent,-1.22+i*.102,.11,1.49,.037,.016,.62);
  for(const z of [1.15,1.83]) mesh(unit,mat("#3a4338"),parent,-.91,.12,z,.78,.06,.06);
  for(const [x,z] of [[1.26,.8],[-.97,-.58]]) mesh(unit,woods,parent,x,.14,z,.29,.28,.24);
  for(let i=0;i<7;i++){
    const angle=i*Math.PI*2/7;
    mesh(sphere,mat("#88806b"),parent,-.87+Math.sin(angle)*.23,.08,.61+Math.cos(angle)*.23,.11,.07,.095);
  }
  const flame=mesh(cone,new T.MeshStandardMaterial({color:"#e3b05e",emissive:"#ee722d",emissiveIntensity:1.4}),
                   parent,-.87,.14,.61,.108,.26,.105,false);
  flame.rotation.y=Math.PI/4;
  const lamp=new T.PointLight("#f4ad60",quality==="low"?0:1.9,4.2,1.8);
  lamp.position.set(-.87,.35,.61);parent.add(lamp);
  return {flame,lamp};
}

export function community(parent,layout,center){
  const position=([y,x])=>[x-center,y-center];
  const plots=(layout.farm??[]).map(cell=>{
    const [x,z]=position(cell);
    mesh(unit,mat("#584637"),parent,x,.025,z,.79,.05,.8);
    for(const edge of [-.40,.40]){
      mesh(unit,mat("#77604a"),parent,x+edge,.05,z,.035,.055,.82,false);
      mesh(unit,mat("#77604a"),parent,x,.05,z+edge,.82,.055,.035,false);
    }
    const leaves=[];
    for(const dx of [-.22,0,.22])for(const dz of [-.22,.22]){
      const plant=mesh(sphere,mat("#738c54"),parent,x+dx,.07,z+dz,.08,.04,.08,false);
      leaves.push(plant);
    }
    return leaves;
  });
  for(const cell of layout.beds??[]){
    const [x,z]=position(cell);
    mesh(unit,mat("#655849"),parent,x,.03,z,.42,.06,.68,false);
    mesh(unit,mat("#848366"),parent,x,.07,z+.03,.36,.06,.5,false);
    mesh(unit,mat("#bbb08e"),parent,x,.11,z-.21,.33,.06,.13,false);
  }
  const [x,z]=position(layout.store);
  mesh(unit,mat("#785e45"),parent,x-.29,.09,z-.29,.29,.18,.27);
  mesh(unit,mat("#8f7652"),parent,x-.29,.189,z-.29,.31,.04,.29);
  return plots;
}
export function marking(label,root,x,y,z,scale=1){
  const canvas=document.createElement("canvas");canvas.width=192;canvas.height=96;
  const ctx=canvas.getContext("2d");
  ctx.strokeStyle="#d1bc8966";ctx.strokeRect(4,5,184,86);
  ctx.font="bold 54px Georgia";ctx.fillStyle="#e9d6ac";ctx.textAlign="center";
  ctx.fillText(label,96,66);
  const t=new T.CanvasTexture(canvas);t.colorSpace=T.SRGBColorSpace;
  const m=mesh(unit,new T.MeshBasicMaterial({map:t,transparent:true,depthWrite:false}),root,x,y,z,scale,.009,scale*.5,false);
  return m;
}

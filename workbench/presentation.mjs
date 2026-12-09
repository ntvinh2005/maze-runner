import {at} from "./replay.mjs";

const critical = new Set(["artifact","puzzle","shift","patrol_hit","runner_eliminated","team_escape"]);
const beat = new Set(["puzzle","shift","team_escape"]);

export function timeline(replay){
  return replay.events.filter(e=>critical.has(e.kind));
}

export function shot(replay,tick,mode,selected,marks){
  if(mode==="wide")return null;
  const b=at(replay,tick),a=at(replay,tick+1);
  const mix=tick-Math.floor(tick);
  const event=mode==="director"?marks.findLast(e=>e.tick<=tick&&tick<e.tick+5):null;
  const subject=event?.runner??event?.runners?.[0]??selected;
  const point=event?.opened??event?.cell??b.positions[subject];
  if(!point)return null;
  if(!event&&mode==="director")return null;
  if(event){
    const blend=Math.min(1,(tick-event.tick)/.8,(event.tick+5-tick)/.8);
    return {x:point[1],y:point[0],zoom:1+blend*.72};
  }
  return {y:point[0]+(a.positions[subject][0]-point[0])*mix,
          x:point[1]+(a.positions[subject][1]-point[1])*mix,zoom:1.85};
}

export function pace(tick,events){
  const event=events.findLast(e=>tick>=e.tick-.55&&tick<e.tick+2.7);
  return event?(beat.has(event.kind)?.42:.6):1.35;
}

export function presentationEvents(replay){
  const strategic=(replay.cognition?.goals??[]).flatMap(goal=>
    goal.reason==="observed blocked corridor"?[{kind:"replan",runner:goal.agent,tick:goal.tick+goal.duration}]:[]);
  return [...replay.events,...strategic].sort((a,b)=>a.tick-b.tick);
}


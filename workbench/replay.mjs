export const COLORS = ["#e2bb67","#89c6c0","#e79780","#b8a3dd","#b8c58a"];
export const NAMES = ["Mica","Fen","Ember","Nettle","Sable"];
export const MOVES = ["Stay","North","South","East","West"];
export const important = ["artifact","puzzle","night","dawn","shift","patrol_hit","runner_eliminated","escape","team_escape","team_defeat","timeout"];

export function verify(data) {
  if (!data || data.schema !== 1 || data.source !== "simulation" || !data.rules || !data.outcome ||
      !Array.isArray(data.frames) || !data.frames.length || !Array.isArray(data.board) ||
      data.board.length !== data.rules.size || !data.board.every(row=>row.length===data.rules.size) ||
      !Array.isArray(data.events) || !data.initial?.positions ||
      !data.frames.every(frame=>frame.state?.positions && Array.isArray(frame.move))) {
    throw new Error("This file is missing simulation replay data or uses an unsupported replay schema.");
  }
  return data;
}

export function at(data, tick) {
  return data.frames[Math.min(Math.max(Math.floor(tick)-1,-1),data.frames.length-1)]?.state ?? data.initial;
}

export function boardAt(data, tick) {
  const board = data.board.map(row=>row.slice());
  for (const e of data.events) {
    if(e.kind==="shift" && e.tick <= tick){
      board[e.opened[0]][e.opened[1]]=1;
      board[e.closed[0]][e.closed[1]]=0;
    }
  }
  return board;
}

export function eventText(e) {
  const coordinate = p => `(${p[1]+1}, ${p[0]+1})`;
  switch(e.kind){
    case "artifact": return `${NAMES[e.runner]} recovered a relic`;
    case "puzzle": return `${e.runners.map(i=>NAMES[i]).join(" + ")} unlocked the passage`;
    case "night": return "Night fell";
    case "replan": return `${NAMES[e.runner]} replanned after seeing a blocked corridor`;
    case "dawn": return "Dawn · night patrols withdrew";
    case "runner_eliminated": return `${NAMES[e.runner]} was caught by patrol ${e.patrol+1}`;
    case "team_defeat": return "No active Runners remain";
    case "patrol_hit": return `Patrol ${e.patrol+1} staggered ${NAMES[e.runner]}`;
    case "shift": return `Opened ${coordinate(e.opened)} · closed ${coordinate(e.closed)}`;
    case "escape": return `${NAMES[e.runner]} crossed the gate`;
    case "team_escape": return "The whole team escaped";
    case "timeout": return "Time expired";
    default: return e.kind;
  }
}

export function advance(tick, elapsed, speed, duration) {
  return Math.min(duration,tick+elapsed*speed/145);
}


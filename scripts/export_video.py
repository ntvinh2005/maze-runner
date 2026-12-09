"""Render an actual replay to a deterministic local 1080p, 30 fps MP4."""
import argparse
import base64
from pathlib import Path
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright


INIT = """
async ({path}) => {
  const {at, eventText, verify} = await import("/workbench/replay.mjs");
  const {render} = await import("/workbench/paint.mjs");
  const response = await fetch(path);
  if (!response.ok) throw new Error("Could not read the replay");
  const replay = verify(await response.json());
  const board = document.createElement("canvas");
  board.width = board.height = 900;
  const canvas = document.createElement("canvas");
  canvas.width = 1920; canvas.height = 1080;
  const ctx = canvas.getContext("2d");
  function text(value,x,y,font="#f1e9cd",style="24px Georgia"){
    ctx.fillStyle=font;ctx.font=style;ctx.fillText(value,x,y);
  }
  function policy(value,y){
    let size=25;
    do { ctx.font=size+"px Consolas"; size--; } while(ctx.measureText(value).width>450&&size>10);
    ctx.fillStyle="#f1e9cd";ctx.fillText(value,76,y);
  }
  window.renderVideoFrame = tick => {
    const t = Math.min(tick,replay.frames.length);
    const whole = Math.floor(t);
    const state = at(replay,whole);
    const escaped = state.escaped.filter(Boolean).length;
    const total = replay.rules.runners;
    const mark = replay.events.findLast(e => ["shift","artifact","puzzle","night","escape","team_escape","timeout"].includes(e.kind)&&e.tick<=whole);
    const ids = replay.events.find(e=>e.kind==="puzzle")?.runners ?? [];
    const selected = mark?.kind==="puzzle" ? ids[0] : -1;
    render(board,replay,t,{trails:true,selected});
    ctx.fillStyle="#131e17"; ctx.fillRect(0,0,1920,1080);
    ctx.fillStyle="#233126"; ctx.fillRect(38,40,542,1000);
    ctx.strokeStyle="#637253"; ctx.strokeRect(38,40,542,1000);
    ctx.drawImage(board,645,47,984,984);
    const gold="#d2b371", subtle="#aeb9a1", paper="#f1e9cd";
    text("VIBERS  /  SIMULATION RECORDINGS",76,99,gold,"bold 20px Consolas");
    text("THE MAZE",76,193,paper,"71px Georgia");
    text("A World That Learns",78,243,subtle,"33px Georgia");
    ctx.strokeStyle="#637253";ctx.strokeRect(76,277,463,1);
    text("RUNNERS",76,330,gold,"bold 18px Consolas");
    policy(replay.policies.runner,369);
    text("ADMINISTRATOR",76,423,gold,"bold 18px Consolas");
    policy(replay.policies.admin,462);
    text("ELAPSED / ESCAPED",76,533,gold,"bold 18px Consolas");
    text(`Tick ${whole}   ·   ${escaped} of ${total}`,76,580,paper,"36px Georgia");
    text("RELICS / PASSAGE",76,645,gold,"bold 18px Consolas");
    text(`${replay.rules.artifacts-state.artifacts.length} of ${replay.rules.artifacts}   ·   ${state.open?"Open":"Sealed"}`,76,690,paper,"36px Georgia");
    text("SEED "+replay.seed,76,996,subtle,"21px Consolas");
    const progress = t/replay.frames.length;
    ctx.fillStyle="#40513d";ctx.fillRect(675,1027,925,5);
    ctx.fillStyle=gold;ctx.fillRect(675,1027,925*progress,5);
    if(mark){
      let caption = eventText(mark);
      if(mark.kind==="puzzle") caption = ids.map(i=>["Mica","Fen","Ember","Nettle"][i]).join(" + ")+" opened the gate";
      ctx.fillStyle="#162018";ctx.fillRect(71,755,470,120);
      text("LATEST EVENT  /  T+"+String(mark.tick).padStart(3,"0"),91,790,gold,"bold 18px Consolas");
      ctx.font="29px Georgia";
      while(ctx.measureText(caption).width>430)caption=caption.slice(0,-2)+"…";
      text(caption,91,839,paper,"29px Georgia");
    }
    return canvas.toDataURL("image/jpeg",.91).split(",")[1];
  };
  return replay.frames.length;
}
"""


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("replay",help="Replay URL path relative to the local server")
    cli.add_argument("--out",required=True)
    cli.add_argument("--base",default="http://127.0.0.1:8765")
    cli.add_argument("--browser",default="msedge")
    cli.add_argument("--ticks-per-second",type=float,default=6.)
    args = cli.parse_args()
    if args.ticks_per_second<=0:
        raise ValueError("Ticks per second must be positive")
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_name(output.stem+".tmp.mp4")
    fps = 30
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-y","-hide_banner","-loglevel","error","-f","image2pipe",
               "-framerate",str(fps),"-vcodec","mjpeg","-i","-","-an","-c:v","libx264",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(temporary)]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.browser)
        page = browser.new_page()
        page.goto(args.base+"/workbench/replay.mjs")
        ticks = page.evaluate(INIT,{"path":"/"+args.replay.replace("\\","/").lstrip("/")})
        frames = round((ticks/args.ticks_per_second+2)*fps)
        if frames>6000:
            raise ValueError("Export exceeds 6000 frames. Increase playback speed.")
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ffmpeg:
            for i in range(frames):
                tick = max(0,(i/fps-.5)*args.ticks_per_second)
                image = page.evaluate("tick=>window.renderVideoFrame(tick)",tick)
                ffmpeg.stdin.write(base64.b64decode(image))
            ffmpeg.stdin.close()
            if ffmpeg.wait()!=0:
                raise RuntimeError("FFmpeg could not encode the replay")
        browser.close()
    temporary.replace(output)
    print(f"Exported {frames} frames at {fps} fps to {output}")


if __name__=="__main__":
    main()


"""Freeze a model per arm from development metrics alone."""
import json
from pathlib import Path
from shutil import copyfile

ROOT=Path("artifacts/v581")


def main():
    selected={}
    for arm in ("e3","e4","e5","e6"):
        options=[]
        for tag in ("a","b"):
            path=ROOT/(arm+"-"+tag+".json")
            if not path.is_file():
                continue
            stats=json.loads(path.read_text(encoding="utf-8"))["stats"]
            dev=stats["dev"]
            options.append(((dev["mean"],-dev["harmful_selected"],dev["margin"]),path,stats["seed"]))
        if options:
            score,path,seed=max(options,key=lambda x:x[0])
            copyfile(path,ROOT/(arm+".json"))
            selected[arm]=dict(checkpoint=path.name,seed=seed,dev_mean=score[0],margin=score[2])
    (ROOT/"selection.json").write_text(json.dumps(selected,indent=2)+"\n",encoding="utf-8")
    print(selected,flush=True)


if __name__=="__main__":
    main()

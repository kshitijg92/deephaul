"""Offline real-stdio dev episodes and anchored replay. No vendor or HTTP client."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tests/integration"))

from v1_batch import Batch, job
from deephaul.core import engine
from deephaul.harness.bundle import build_bundle
from deephaul.harness.sandbox import PolicySandbox
from deephaul.tools.build_dh_api import build
from deephaul.tools.replay import validate


def deploy(path,rung=None):
    api = build(path/"runtime")
    source=ROOT/"deephaul/baselines"
    if rung is not None:
        source=path/"candidate"
        source.mkdir()
        for candidate in (ROOT/"deephaul/baselines").glob("frp*"):
            shutil.copyfile(candidate,source/candidate.name)
        config=json.loads((source/"frp_config.json").read_bytes())
        for name,value in zip(("particles","beam","outer","inner"),config["ladder"][rung],strict=True):
            config[name]=value
        (source/"frp_config.json").write_text(json.dumps(config,indent=2)+"\n")
    return build_bundle(path/"bundle",submission=source,api=api,
                        rules=ROOT/"docs/RULES.md",api_doc=ROOT/"docs/API.md",
                        kernel=ROOT/"deephaul/planners/a/trip_kernel.py",entry="frp.py")


def select_rung(sums):
    for i in range(len(sums)-1):
        if all(100*sums[i+1][v]<=101*sums[i][v] for v in ("full","fog")):
            return i
    return len(sums)-1


def run(path,start,stop,variants,rung=None):
    if not 0<=start<stop<=64:
        raise ValueError("development runs use only the tuning panel")
    bundle = deploy(path,rung)
    cfgsha = sha256((bundle.root/"submission/frp_config.json").read_bytes()).hexdigest()
    agent = dict(kind="frp",bundle_sha256=bundle.bundle_sha,config_sha256=cfgsha)
    rows = [job(f"frp-{v}-{s:03}",seed=s,config=engine.make_config(variant=v),agent=agent)
            for s in range(start,stop) for v in variants]
    batch = Batch(path/"episodes",rows)
    with batch.server(role="harness",shim=False) as rpc:
        for row in rows:
            begin = batch.start(rpc,row)
            obs = begin["observation"]
            info = {k:v for k,v in row["config"].items() if k not in ("view_radius","obs_format")}
            params = {k:row[k] for k in ("config","job_id","seed_ref","agent")}
            with PolicySandbox(bundle.root,row=row,start=dict(params,run_id=batch.root.name)) as sb:
                reset = sb.request("reset",dict(info=dict(info,width=len(obs["known_terrain"][0]),
                                                           height=len(obs["known_terrain"]))))
                assert reset.frame["error"] is None,reset.frame
                errors=[]
                while obs["status"]["outcome"]=="running":
                    act = sb.request("act",{"obs":obs})
                    if act.frame["error"]:
                        errors.append([obs["status"]["calls_used"]+1,act.frame["error"]])
                    result = rpc("harness.act",dict(episode_id=begin["episode_id"],i=obs["status"]["calls_used"]+1,
                                                 action=act.frame["result"],provenance=act.provenance()))
                    obs = result["observation"]
                final = rpc("episode.finalize",dict(episode_id=begin["episode_id"]))
                sb.write_metrics(batch.root,begin["episode_id"],cfgsha,final["final_hash"])
            summary = dict(seed=row["seed_ref"],variant=info["variant"],cpu=round(sb.cpu_ns/1e9,3),
                           peak=max(c["cpu_ns"] for c in sb.calls)/1e9,rss_kib=sb.peak_rss_bytes//1024,
                           guards=sum(c["reported"]["guard_hits"] for c in sb.calls if c["reported"]),errors=errors,**final)
            print(json.dumps(summary),flush=True)
            with (path/"summary.jsonl").open("a") as f:
                f.write(json.dumps(summary)+"\n")
    batch.seal()
    for name in batch.paths:
        report = validate(batch.root/name,batch.seeds,batch.root,**batch.anchors)
        if not report["ok"]:
            raise AssertionError(report)
    print("validated",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("start",type=int)
    parser.add_argument("stop",type=int)
    parser.add_argument("variants",nargs="*",default=["full","fog"])
    parser.add_argument("--rung",type=int,choices=(0,1,2))
    args=parser.parse_args()
    run(args.path,args.start,args.stop,args.variants,args.rung)

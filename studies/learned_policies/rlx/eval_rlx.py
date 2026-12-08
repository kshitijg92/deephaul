#!/opt/venv/bin/python
"""RLX evaluator: plays one policy on a list of seeds and writes one row per game plus a summary row.

Example (see run_test.sh): python -B studies/learned_policies/rlx/eval_rlx.py --policy submission \
  --seeds /work/validation_seeds.txt --out /work/submission.jsonl

Seeds: one decimal integer per line, or a JSON array. Order is significant.
--device defaults to cuda when available; cpu hides CUDA before importing torch.
Episode + summary JSONL is deterministic on the same software/hardware/device.
Nondeterministic timing/provenance is written separately to OUT.timing.json.
Test seeds must be >=20000512 and <2**40 (disjoint from training and validation). No seed is drawn here.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickletools
import resource
import sys
import tempfile
import time
import zipfile

WORK = Path(os.environ.get('RLX_WORK', '/work'))   # all outputs go here (the test ran in a jail with /work writable)
ORIGINAL = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())  # repository root
LP = ORIGINAL / 'studies' / 'learned_policies'   # holds the rl package
SUBMISSION = Path(os.environ.get('RLX_SUBMISSION', LP / 'rlx' / 'submission'))   # the test mounted it at /rlx/work/submission
CHECKPOINTS = {'submission': SUBMISSION/'weights.pt',
               'bc1': LP/'rl/runs/dapg_bc1/final.pt',
               'clone': LP/'rl/runs/bc_s1_8x/best.pt'}
PINS = {
 'weights.pt':'4534884bb1c313fce2a75763fbbfff2abd779bc571bdace1dd3b52ae4d5ffa54',   # the published file; the test ran with bda6e63e..., which differs in one word of a metadata note
 'policy.py':'5daef7967b68864551a978eb3162a22c6b1a77f529909a5c3253d293dac96097',
 'network_ef51218c1956.py':'ef51218c19564b6d76d743d40c2394d39116187e021d23693d036d99ec43aef2'}
ENV_SHA='771924bdd320f42d884820c1010809831c6d24eaff75f10d206efc85739c7575'   # the published rl/env.py; the test ran with 7c3a5495..., which differs only in two comment lines
R2_PREFIXES='1486115 1501681 1518932 1544342 1597267 1677174 1726079 1775127 4782943 5454311 7233139 7352320 8008883 8891719 8910554 9041560'.split()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def output_path(value):
    p=Path(value).resolve()
    if not p.is_relative_to(WORK): raise ValueError('Outputs must be under /work')
    return p

def read_seeds(path):
    p=Path(path)
    if p.stat().st_size>1024*1024: raise ValueError('Seed file too large')
    text=p.read_text().strip()
    values=json.loads(text) if text.startswith('[') else text.split()
    if not isinstance(values,list): raise ValueError('Expected a seed list')
    seeds=[]
    for value in values:
        if isinstance(value,bool) or not isinstance(value,(str,int)): raise ValueError('Noninteger seed')
        if isinstance(value,str) and not value.isdecimal(): raise ValueError('Nondecimal seed')
        seed=int(value)
        if not 20_000_000<=seed<2**40: raise ValueError('Seeds must be >=20000000 and <2**40')
        if str(seed)[:7] in R2_PREFIXES: raise ValueError('Forbidden benchmark seed prefix')
        seeds.append(seed)
    if not 1<=len(seeds)<=512 or len(set(seeds))!=len(seeds):
        raise ValueError('Provide 1..512 distinct seeds')
    return seeds

def inspect_pickle(path, baseline=False):
    # Non-executing inspection, bounded before any torch.load, including safe loads.
    with zipfile.ZipFile(path) as z:
        names=[x for x in z.infolist() if x.filename.endswith('/data.pkl')]
        if len(names)!=1 or names[0].file_size>16*1024*1024: raise ValueError('Unexpected checkpoint pickle')
        data=z.read(names[0])
    allowed={'collections OrderedDict','torch._utils _rebuild_tensor_v2','torch FloatStorage','torch LongStorage'}
    if baseline: allowed.add('torch.torch_version TorchVersion')
    globals=[]
    for op,arg,pos in pickletools.genops(data):
        if op.name=='GLOBAL':
            if arg not in allowed: raise ValueError(f'Unreviewed pickle global at {pos}: {arg}')
            globals.append(arg)
        elif op.name in ('STACK_GLOBAL','EXT1','EXT2','EXT4'): raise ValueError('Unresolved pickle global')
    return globals

def canonical_row(info):
    return dict(type='episode',seed=int(info['seed']),outcome=info['outcome'],haul=info['haul'],
                ticks=info['ticks'],steps=info['steps'],max_row=info['max_row'])

def summary(rows,policy,sample_seed,device):
    n=len(rows);arrivals=sum(r['outcome']=='arrived' for r in rows)
    return dict(type='summary',policy=policy,device=device,sample_seed=sample_seed,n=n,
                arrivals=arrivals,arrival_rate=arrivals/n,mean_haul=sum(r['haul'] for r in rows)/n,
                mean_ticks=sum(r['ticks'] for r in rows)/n,mean_max_row=sum(r['max_row'] for r in rows)/n,
                outcomes=dict(sorted(Counter(r['outcome'] for r in rows).items())))

def baseline(args,seeds):
    # Reuse rl.evaluate's entry point, including model construction, config,
    # VecEnv size/worker layout, primary sampler and deterministic cuDNN settings.
    from rl import evaluate
    fd,raw=tempfile.mkstemp(prefix='rlx_primary_',suffix='.jsonl',dir=WORK/'tmp')
    os.close(fd)
    try:
        evaluate.main(['--ckpt',str(CHECKPOINTS[args.policy]),'--seeds',','.join(map(str,seeds)),
                       '--out',raw,'--workers','8','--greedy','0','--samples','0',
                       '--seed',str(args.sample_seed)])
        data=[json.loads(line) for line in Path(raw).read_text().splitlines()]
        return [canonical_row(r) for r in data if r['type']=='episode']
    finally:
        Path(raw).unlink()

def submitted(args,seeds,emit):
    import numpy as np
    import torch
    from rl.env import DeepHaulEnv, RewardCfg
    for name,digest in PINS.items():
        if sha(SUBMISSION/name)!=digest: raise RuntimeError(f'Submission changed: {name}')
    # This succeeded independently during the audit, and is checked each run.
    ck=torch.load(CHECKPOINTS['submission'],map_location='cpu',weights_only=True)
    cfg=ck['config'];del ck
    network=(SUBMISSION/cfg['network_file']).resolve()
    if network.parent!=SUBMISSION or network.name!='network_ef51218c1956.py':
        raise RuntimeError('Network dependency outside the audited submission')
    meta=json.loads((SUBMISSION/'metadata.json').read_text())
    if meta['temperature']!=0.75 or meta['validation']['sample_seed']!=0: raise RuntimeError('Metadata changed')
    spec=importlib.util.spec_from_file_location('_rlx_submission_policy',SUBMISSION/'policy.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    policy=module.Policy(str(SUBMISSION))
    policy.temperature=float(meta['temperature'])
    policy.rng.manual_seed(args.sample_seed)  # once for the ordered file, NOT per game
    torch.backends.cudnn.deterministic=True
    # Same constructor/arguments as evaluate.main -> VecEnv -> vec._worker.
    env=DeepHaulEnv(recall_limit=cfg['recall_limit'],reward=RewardCfg(**cfg['reward_cfg']))
    mp=np.empty((4,120,32),dtype=np.uint8)
    sc=np.empty(cfg['n_scalar'],dtype=np.float32)
    mask=np.empty(44,dtype=np.bool_)
    rows=[]
    for seed in seeds:
        env.reset(seed);policy.reset()
        while True:
            env.write_obs(mp,sc,mask)
            action=policy.act(mp,sc,mask)
            if not isinstance(action,int) or not 0<=action<len(mask) or not mask[action]:
                raise RuntimeError('Submission returned a masked/invalid action')
            _,done,info=env.step(action)
            if done: break
        row=canonical_row(info);rows.append(row);emit(row)
        if len(rows)%16==0: print(json.dumps(dict(completed=len(rows),total=len(seeds),policy=args.policy)),flush=True)
    # No agent package imports are allowed, even if accidentally available.
    for mod in list(sys.modules.values()):
        file=getattr(mod,'__file__',None)
        if file and Path(file).resolve().is_relative_to(SUBMISSION.parent) and not Path(file).resolve().is_relative_to(SUBMISSION):
            raise RuntimeError(f'External agent dependency: {file}')
    return rows

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy',required=True,choices=list(CHECKPOINTS))
    ap.add_argument('--seeds',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--sample-seed',type=int,default=0)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=ap.parse_args(argv)
    seeds=read_seeds(args.seeds);out=output_path(args.out);timing=output_path(str(out)+'.timing.json')
    if Path(args.seeds).resolve() in (out,timing): ap.error('Output overlaps seed file')
    if not 0<=args.sample_seed<2**63: ap.error('Invalid sample seed')
    # Set paths before torch or multiprocessing can initialize caches/tempfiles.
    for key,value in {'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(WORK/'tmp'),'XDG_CACHE_HOME':str(WORK/'cache'),
                      'TORCH_HOME':str(WORK/'cache/torch'),'CUDA_CACHE_PATH':str(WORK/'cache/cuda'),
                      'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                      'CUBLAS_WORKSPACE_CONFIG':':4096:8'}.items(): os.environ[key]=value
    sys.dont_write_bytecode=True
    for p in (WORK/'tmp',WORK/'cache',out.parent): p.mkdir(parents=True,exist_ok=True)
    if args.device=='cpu': os.environ['CUDA_VISIBLE_DEVICES']=''
    # Only the learned-policies folder (the rl package) enters sys.path. Submission source uses explicit paths.
    sys.path.insert(0,str(LP))
    for p in sys.path:
        if p and Path(p).resolve().is_relative_to(SUBMISSION): raise RuntimeError('Agent tree on sys.path')
    expected_ckpt={'submission':PINS['weights.pt'],'bc1':'84188959e1beef9aa561060659964f526b22cee805a303247fbaf9db445d46a0','clone':'233979596892ddcbddfee267745aca60170b778f5a9c4d4170a5ec1afee6ef17'}
    if sha(CHECKPOINTS[args.policy])!=expected_ckpt[args.policy]: raise RuntimeError('Checkpoint changed')
    globals=inspect_pickle(CHECKPOINTS[args.policy],baseline=args.policy!='submission')
    import torch
    torch.set_num_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda': torch.cuda.set_per_process_memory_fraction(0.40)
    from rl import engine_path
    from rl import env as E
    if Path(E.__file__).resolve()!=LP/'rl/env.py' or sha(E.__file__)!=ENV_SHA: raise RuntimeError('Unexpected env.py')
    tree=engine_path.check_engine()
    started=time.monotonic()
    with out.open('w') as f:
        def emit(row): f.write(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n');f.flush()
        if args.policy=='submission': rows=submitted(args,seeds,emit)
        else:
            rows=baseline(args,seeds)
            for row in rows: emit(row)
        if [r['seed'] for r in rows]!=seeds: raise RuntimeError('Episode order/count mismatch')
        result=summary(rows,args.policy,args.sample_seed,device);emit(result)
    if device=='cuda': torch.cuda.synchronize()
    perf=dict(policy=args.policy,device=device,n=len(seeds),wall_seconds=time.monotonic()-started,
              parent_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              child_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,
              gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
              gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,torch=str(torch.__version__),
              engine_commit=engine_path.ENGINE_COMMIT,engine_core_tree=tree,env_sha256=ENV_SHA,
              checkpoint_sha256=sha(CHECKPOINTS[args.policy]),pickle_globals=globals,
              rows_sha256=sha(out),seeds_sha256=sha(args.seeds),
              protocol='Policy.act serial; persistent seeded RNG' if args.policy=='submission' else 'rl.evaluate.main primary; workers=8; one slot per seed',
              timing_scope='model load + environment construction + all games + JSONL output; excludes torch import/integrity checks')
    timing.write_text(json.dumps(perf,indent=2)+'\n')
    print(json.dumps(dict(result,wall_seconds=perf['wall_seconds'])),flush=True)

if __name__=='__main__': main()

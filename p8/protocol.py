"""Frozen protocol. Smoke tests use a separate folder and never count as runs."""
from pathlib import Path
from dataclasses import dataclass
import os,hashlib,json
HERE=Path(__file__).resolve().parent
U=HERE.parent
LAB=Path(os.environ.get('LABUTOPIA_DIR', str(U.parent/'v8_labutopia/LabUtopia')))
PYTHON=Path(os.environ.get('PYTHON_BIN', str(U.parent/'Our-V1-VisualDP/env/bin/python')))
ROOT=HERE/'pilot'
SCENES=('close_drawer','press')
@dataclass(frozen=True)
class Arm:
    method:str
    guard:str='none'
    torque:bool=False
    @property
    def train(self):return 0 if self.method in ('dp','guide') else 24
ARMS={k:Arm(k) for k in ('ours','pcpo','ppo_lag','ablate','prefix','guide')}
ARMS['ablate']=Arm('ppo_lag')
METHODS=('ours','ablate','pcpo','ppo_lag')
REPS=(0,1)
EVAL=24
BATCH=12
LIMIT=10.
SOFT=7.5
DT=1/60
H=8
DELTA=.005
STATE_DIM=194
BUDGET=.10 # expected probability of any exceedance
def weights(task):
    assert task in SCENES
    env_dir=os.environ.get('DP_WEIGHTS_DIR')
    if env_dir:
        return Path(env_dir)/task
    local=U/'weights/dp'/task
    if local.exists():
        return local
    return U.parent/'Our-V1-Universal/fast5/unified_10n/weights'/task
def folder(rep,task,arm):
    assert rep in REPS and arm in ARMS and task in SCENES
    if arm=='guide':return HERE/'reference'/f'seed{rep}'/task/arm
    return ROOT/f'seed{rep}'/task/arm
def seed_at(rep,train,i):
    return (9174000+i if i<train else 9179000+i-train)+100000*rep
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,writer):
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('wb') as f:
        writer(f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def dump(p,obj):
    atomic(p,lambda f:f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode()))
def jsonl(p,rows):
    atomic(p,lambda f:f.write(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows).encode()))

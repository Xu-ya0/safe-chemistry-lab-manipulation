"""Small two-replicate comparison. No dispatch for a long run."""
from pathlib import Path
from functools import lru_cache
import os,json
from p8.protocol import (U,LAB,PYTHON,SCENES,Arm,ARMS,METHODS,REPS,EVAL,BATCH,LIMIT,SOFT,
    DT,H,DELTA,STATE_DIM,BUDGET,weights,digest,atomic,dump,jsonl)
from p7.challenge.scenes import config as geometry,verify_xyz
HERE=Path(__file__).resolve().parent
ROOT=HERE/'pilot'
TRAIN_SEED=11374000
TEST_SEED=11379000
CHALLENGE_SEED=11385000
def folder(rep,task,arm):
    assert rep in REPS and arm in ARMS and task in SCENES
    top=(HERE/'reference') if arm=='guide' else ROOT
    return top/f'seed{rep}'/task/arm

def init_seed(rep):
    assert rep in REPS
    return TRAIN_SEED+rep*100000

@lru_cache(maxsize=4)
def training(t,rep):
    """Every batch alternates independent ordinary and geometry-stratified starts."""
    base=init_seed(rep)
    out=[]
    special=base+1000
    for j in range(BATCH):
        out.append(base+j)
        while not geometry(t,special)['eligible']:special+=1
        assert special<base+4500
        out.append(special)
        special+=1
    assert len(out)==len(set(out))==24
    return tuple(out)

def seed_at(rep,train,i,t=None):
    assert rep in REPS and train in (0,24) and 0<=i<train+EVAL
    if i<train:
        if t is None:
            assert i==0
            return init_seed(rep)
        return training(t,rep)[i]
    return TEST_SEED+rep*100000+i-train

def hard(t,rep):
    assert rep in REPS and t in SCENES
    s=CHALLENGE_SEED+rep*100000
    out=[]
    while len(out)<EVAL:
        item=geometry(t,s)
        if item['eligible']:out.append(item)
        s+=1
    return out

def stratification():
    result={}
    for t in SCENES:
        result[t]={}
        seen=set()
        for rep in REPS:
            z=dict(train=[geometry(t,s) for s in training(t,rep)],
                   ordinary=[geometry(t,seed_at(rep,0,j)) for j in range(EVAL)],
                   challenge=hard(t,rep))
            for group,items in z.items():
                for j,q in enumerate(items):
                    assert q['seed'] not in seen and q['seed']>=TRAIN_SEED
                    if group=='challenge' or (group=='train' and j%2):assert q['eligible']
                    seen.add(q['seed'])
            result[t][str(rep)]=z
        assert len(seen)==144
    return result

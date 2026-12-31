"""Train-only critic, each head estimates cost-to-go and a local peak load cost.

Columns 0 and 1 are fitted jointly with a shared trunk within each head. The
asymmetric heads are expectiles, not quantiles or independent safety bounds.
"""
from p4.protocol import *
from p2.controller import critic
from p3.learn import discount,short_cost
from critic import DualSynthesisCostCritic
from gymnasium.spaces import Box
from torch import nn
import torch
import torch.nn.functional as F

WARM=HERE/'weights'
LOOK=12
def inputs(X):
    # Same force encoder, pair estimates and relative kinematics for all critics.
    # Exclude absolute joint configuration and any future / object-pair labels.
    z=X[:,160:173]
    gap=z[:,5]
    v=z[:,2]
    extra=torch.stack([(gap*5).clamp(-2,2),z[:,6].abs(),z[:,7].abs(),
                   v*z[:,4],(v*X[:,156]),z[:,8].sqrt()],-1)
    return torch.cat([X[:,123:128],X[:,144:160],z,extra],1).clamp(-3,3)
D=40
def build(dual):
    if dual:
        m=DualSynthesisCostCritic(Box(-float('inf'),float('inf'),(D,)),Box(-1.,1.,(8,)),[64,64],'tanh')
        for net in m.net_lst:net[-1]=nn.Linear(64,2)
    else:
        m=critic(D)
        m[-1]=nn.Linear(64,2)
    return m

def forecast(post):
    peak=F.pad(post,(0,LOOK-1)).unfold(0,LOOK,1).amax(1)
    return (peak/LIMIT).square().clamp(0,1.25)
def labels(post,lens):
    ys=[]
    for y in post.split(lens):
        e=(y>LIMIT).float()
        e=e*(e.cumsum(0)==1)
        C=discount(short_cost(y,e),.92).clamp(0.,1.5)
        ys.append(torch.stack([C,forecast(y)],1))
    return torch.cat(ys)
def sample_set(X):
    near=((X[:,170:173].sum(1)>.02)|(X[:,168]>.01)|(X[:,165].abs()<.4)|(X[:,156]>.15))
    imminent=(X[:,156]>.3)|((X[:,165].abs()<.2)&(X[:,162]>.25))
    def rows(m):
        j=m.nonzero().flatten()
        return j if len(j) else torch.arange(len(X))
    return (torch.arange(len(X)),rows(near),rows(imminent))
def draw(s,g,n=512):
    assert n%4==0
    return torch.cat([q[torch.randint(len(q),(k,),generator=g)] for q,k in zip(s,(n//4,n//4,n//2))])
def train_loss(net,x,y,dual):
    if dual:
        out=net.forward_dual(x)
        pairs=zip(out,(.15,.90))
    else:pairs=((net(x),.50),)
    loss=0.
    for p,tau in pairs:
        e=y-p
        # Same physical-cost and return targets on every arm.
        loss=loss+2*(torch.where(e>=0,tau,1.-tau)*e.square()).mean()
    return loss/(2. if dual else 1.)
def warm_path(t,dual):
    return WARM/(t+('_dual' if dual else '_single')+'.pt')
def init(t,dual):
    model=build(dual)
    weights=torch.load(warm_path(t,dual),map_location='cpu',weights_only=True)
    model.load_state_dict(weights['model'])
    return model
@torch.no_grad()
def predict(net,X,M,dual):
    x=inputs(X)
    if dual:
        v1,v2=net.forward_dual(x)
        low=torch.minimum(v1,v2)
        hi=torch.maximum(v1,v2)
        sigma=net.controller.sigma[M]
    else:
        low=hi=net(x)
        sigma=X.new_zeros(len(X))
    C=torch.lerp(low[:,0],hi[:,0],sigma).clamp(0.,1.5)
    return C,sigma,low[:,1].clamp(0,1.25),hi[:,1].clamp(0,1.25)

@torch.no_grad()
def evaluate(model,X,M):
    if model.n_updates==0:
        # The shared collector did not evaluate a critic. Re-score its states
        # using the frozen pre-update weights when creating each training batch.
        z=X.new_zeros(len(X))
        return torch.stack([z,z,z+1,z,z,z],-1)
    c,s,a,b=predict(model.cost,X,M,model.arm=='ours')
    return torch.stack([model.value(X).flatten(),c,torch.ones_like(c),s,a,b],-1)

def update_critics(model,B,lens,rng):
    dual=model.arm=='ours'
    keys=('X','M','R','Y')
    for tup in zip(*(B[k].split(lens) for k in keys)):
        model.replay.append(tuple(x.detach().clone() for x in tup))
    model.replay=model.replay[-128:]
    X,M,R,Y=[torch.cat(v,0) for v in zip(*model.replay)]
    x=inputs(X);s=sample_set(X)
    # A modest replay step keeps the short-horizon predictor anchored to P2.
    # Historical examples are never used in the policy or reward gradient.
    hist=history_replay(model.scene)
    for _ in range(48):
        i=draw(s,rng)
        j=torch.randint(len(hist[0]),(256,),generator=rng)
        y=torch.cat([Y[i],hist[1][j]])
        z=torch.cat([x[i],hist[0][j]])
        loss=(model.value(X[i]).flatten()-R[i]).square().mean()+train_loss(model.cost,z,y,dual)
        if not torch.isfinite(loss):raise ArithmeticError('critic loss')
        model.opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.value.parameters(),*model.cost.parameters()],2.,error_if_nonfinite=True)
        model.opt.step()
    if dual:
        with torch.no_grad():
            # Use the old, out-of-sample forecasts to adapt the next update.
            model.cost.controller.update_hyperparams(B['heads'][:,0],B['heads'][:,1],B['M'],
                B['Y'][:,1],B['Y'][:,1])
    return float(loss.detach())
def replay_path(t):return WARM/(t+'_replay.pt')
def history_replay(t):
    return torch.load(replay_path(t),weights_only=True,map_location='cpu')

def fit(t):
    from p4.history import load,data
    d=load(t,'fit');X=d['X']
    assert len(d['records'])==256 and all(r['phase']=='train' for r in d['records'])
    x=inputs(X);Y=labels(d['post'],[r['n'] for r in d['records']])
    assert x.size(1)==D
    s=sample_set(X);g=torch.Generator().manual_seed(701003)
    ix=draw(s,g,32768)
    replay=replay_path(t)
    assert not replay.exists()
    atomic(replay,lambda f:torch.save((x[ix],Y[ix]),f))
    for dual in (False,True):
        path=warm_path(t,dual)
        assert not path.exists()
        torch.manual_seed(702931)
        model=build(dual)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002)
        g=torch.Generator().manual_seed(709117)
        for i in range(900):
            ids=draw(s,g)
            loss=train_loss(model,x[ids],Y[ids],dual)
            if i==700:opt.param_groups[0]['lr']=.0005
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        print('fit',t,dual,len(x),float(loss.detach()),flush=True)
        obj=dict(model=model.state_dict(),historical=digest(data(t,'fit')),look=LOOK,dual=dual,
                 source=digest(Path(__file__)),updates=900)
        atomic(path,lambda f:torch.save(obj,f))

if __name__=='__main__':
    torch.set_num_threads(2)
    WARM.mkdir(exist_ok=True)
    for t in SCENES:fit(t)

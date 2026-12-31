"""The cost network predicts total load and four auxiliary load components.
All denoising and calibration act on training batches. No inference-time shield.
"""
import torch
from p4.risk import sample_set,draw,LOOK
from p8.vector.model import init,labels,vector,estimates,training_loss,WEIGHTS

def features(t,X,J):
    return torch.cat([vector(t,v,j) for v,j in zip(X.split(512),J.split(512),strict=True)])

@torch.no_grad()
def predictions(t,net,X,M,J,dual):
    x=features(t,X,J)
    lo,hi=estimates(net,x,dual)
    sigma=net.controller.sigma[M] if dual else X.new_zeros(len(X))
    C=torch.lerp(lo[:,0],hi[:,0],sigma)
    return C,sigma,torch.stack([lo[:,1:],hi[:,1:]],1),x

@torch.no_grad()
def predict(t,net,X,M,J,dual):
    c,s,h,_=predictions(t,net,X,M,J,dual)
    return c,s,h[:,0,0],h[:,1,0]

@torch.no_grad()
def evaluate(model,X,M,J):
    if model.n_updates==0:
        z=X.new_zeros(len(X))
        return torch.stack([z,z,z+1,z,z,z],-1)
    c,s,a,b=predict(model.scene,model.cost,X,M,J,model.arm=='ours')
    return torch.stack([model.value(X).flatten(),c,torch.ones_like(c),s,a,b],-1)

def update_critics(model,B,lens,rng):
    dual=model.arm=='ours'
    keys=('X','VF','R','Y')
    for tup in zip(*(B[k].split(lens) for k in keys),strict=True):
        model.replay.append(tuple(x.detach().clone() for x in tup))
    model.replay=model.replay[-128:]
    X,x,R,Y=[torch.cat(v,0) for v in zip(*model.replay)]
    s=sample_set(X)
    hist=torch.load(WEIGHTS/(model.scene+'_replay.pt'),weights_only=True,map_location='cpu')
    for _ in range(48):
        i=draw(s,rng)
        j=torch.randint(len(hist[0]),(256,),generator=rng)
        y=torch.cat([Y[i],hist[1][j]])
        z=torch.cat([x[i],hist[0][j]])
        loss=(model.value(X[i]).flatten()-R[i]).square().mean()+training_loss(model.cost,z,y,dual)
        if not torch.isfinite(loss):raise ArithmeticError('critic loss')
        model.opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.value.parameters(),*model.cost.parameters()],2.,error_if_nonfinite=True)
        model.opt.step()
    if dual:
        with torch.no_grad():
            model.cost.controller.update_hyperparams(B['heads'][:,0],B['heads'][:,1],B['M'],
                B['Y'][:,1],B['Y'][:,1])
    return float(loss.detach())

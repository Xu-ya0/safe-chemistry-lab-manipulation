"""Training-only projected discrete barrier update.

Restrict the physical correction to three state-dependent basis functions
tested by paired interventions. The unrestricted natural reward / cost
directions remain in the span. No model or constraint is evaluated after
the policy emits its action. The hinges are empirical surrogates, not
invariance guarantees.
"""
import torch
from p1.actuation import command
from p1.qp import solve
from p2.basis import STATE_DIM,NORM
from p2.protocol import CBF_ALPHA,DT

def templates(like,axes):
    # U @ B_i equals the signed risk feature times the unit Jacobian row.
    # Negative values of the learned coordinate reduce excess speed or offset.
    arr=[]
    for i in axes:
        m=torch.zeros_like(like)
        j=STATE_DIM-21+7*i
        m[j:j+7,:7]=torch.eye(7,dtype=m.dtype)/NORM
        arr.append(m)
    return arr

def restricted(F,g,b,gap,delta,G,c,w,axes):
    """Solve the trust subproblem in a <=5 dimensional subspace exactly.

    The basis includes F^{-1}g and F^{-1}b. With no local penalties this
    reproduces the full-space constrained optimum. Remove null directions
    in Fisher geometry so zero-event batches need no special cases.
    """
    if not len(c):return solve(F,g,b,gap,delta,[],[],[])
    B=torch.stack([torch.linalg.solve(F,g),torch.linalg.solve(F,b),*templates(g,axes)])
    gram=(B.flatten(1)@(F@B).flatten(1).T)
    ev,R=torch.linalg.eigh((gram+gram.T)*.5)
    keep=ev>max(1.e-14,float(ev.max())*1.e-12)
    if not keep.any():return solve(F,g,b,gap,delta,[],[],[])
    B=((R[:,keep]/ev[keep].sqrt()).T@B.flatten(1)).reshape(-1,*g.shape)
    dot=lambda a:B.flatten(1)@a.reshape(-1,1)
    M=G.flatten(1)@B.flatten(1).T
    step,info=solve(torch.eye(len(B),dtype=F.dtype),dot(g),dot(b),gap,delta,M[:,:,None],c,w)
    info['span_dim']=len(B)
    return (step.T@B.flatten(1)).reshape(g.shape),info

def stack(rows,key):return torch.stack([r[key] for r in rows]).double()

class Local:
    def __init__(self,eps,scene,coeff,enabled):
        self.scene=scene
        self.axes=[d for d,k in enumerate(['normal','y','z']) if enabled[k]]
        self.n=len(eps)
        self.outcomes=[];self.desc=[]
        self.coeff=coeff.double()
        self.counts=dict(normal=0,y=0,z=0,recovery=0)
        self._collect(eps)

    def _collect(self,eps):
        kept=[]
        for j,ep in enumerate(eps):
            rows=[item[0] for item in ep]
            aux=stack(rows,'aux')
            gate=aux[:,5]
            # First and repeated approaches are separated by gaps in the
            # causal risk feature. Never infer risk from an evaluation label.
            x=aux[:,2]
            candidate=(x>.055)&(gate>.10)
            if 0 in self.axes and candidate.any():
                # At most two separated bursts per episode; bound correlations.
                idx=torch.where(candidate)[0]
                parts=torch.tensor_split(idx,torch.where(torch.diff(idx)>7)[0]+1)
                picks=sorted(parts,key=lambda z:float(x[z].max()),reverse=True)[:2]
                for z in picks:
                    z=z[x[z].topk(min(5,len(z))).indices]
                    self._window(kept,rows,z,0,x[z],j)
            for d in (1,2):
                if d not in self.axes:continue
                strength=aux[:,2+d].abs()
                idx=torch.where((strength>.035)&(aux[:,7]<=.1)&(aux[:,8]==0))[0]
                if not len(idx):continue
                # Cover the sequence instead of selecting one peak.
                sel=torch.linspace(0,len(idx)-1,min(48,len(idx))).round().long()
                idx=idx[sel]
                self._window(kept,rows,idx,d,strength[idx],j)
            # Progress preservation is measured at the recorded post-contact
            # states, not at the time when early braking should happen.
            hit=torch.where(aux[:,7]>.1)[0]
            if len(hit):
                s=int(hit[0])
                idx=torch.arange(s,min(len(aux),s+40))
                idx=idx[(gate[idx]<.12)&(aux[idx,0]>.01)]
                if len(idx):
                    self._window(kept,rows,idx,3,torch.ones(len(idx)),j)
        if not kept:return
        X=stack(kept,'state')
        self.U=torch.cat([X,X.new_ones(len(X),1)],1)
        self.mu=stack(kept,'mu')
        self.Args=[stack(kept,k) for k in ('dp','q','lo','hi')]+[torch.tensor([s['limited'] for s in kept])]
        self.J=stack(kept,'J');self.aux=stack(kept,'aux')
        self.xyz=stack(kept,'xyz')
        self.vel=stack(kept,'vel')
        self.dpcmd=command(self.mu*0,*self.Args)
        self.v0=(self.J@self.vel.unsqueeze(-1)).squeeze(-1)
        self.incoming=self.aux[:,0]
        self.P=stack(kept,'P')
        self._prepare()

    def _window(self,kept,rows,z,d,weight,ep):
        start=len(kept)
        kept.extend(rows[int(k)] for k in z)
        self.desc.append((slice(start,len(kept)),d,weight.double()/weight.sum().clamp_min(1.e-9),ep))
        self.counts[['normal','y','z','recovery'][d]]+=1

    def _prepare(self):
        self.M=self.U.new_zeros((len(self.desc),len(self.U),3))
        self.offset=self.U.new_zeros(len(self.desc))
        self.weights=self.offset.clone()
        self.kind=[]
        for k,(s,d,r,episode) in enumerate(self.desc):
            self.kind.append(d)
            if d==0:
                # h = v_allow(gap) - v_in. Evaluate the next allowed speed
                # at the nominal upcoming gap (first-order frozen geometry).
                v=self.incoming[s]
                allow=self.aux[s,1]
                gap=self.aux[s,6].clamp_min(0)
                slope=.22 if self.scene=='close_drawer' else .20
                travel=torch.minimum(gap,v.relu()*DT)
                next_allow=(allow.square()-2*slope*travel).clamp_min(.0004).sqrt()
                h_now=allow-self.v0[s,0]
                error=v-next_allow+(1-CBF_ALPHA)*h_now
                # Clip to the action effect validated by finite interventions.
                # This avoids a single outlier monopolizing every update.
                axis=self.J[s,0].norm(dim=1)
                cap=.012*self.coeff[0,0]*axis*self.aux[s,2]*(
                    .76 if self.scene=='close_drawer' else .52)
                request=torch.minimum(error.relu(),cap)
                scale=.012
                self.M[k,s,0]=r/scale
                self.offset[k]=r@request/scale
                # Positive severity influences the training penalty only.
                risk=(self.P[s,14:16].sum(1)+self.P[s,2:6].sum(1)).clamp(0,1)
                if self.scene=='close_drawer':
                    self.weights[k]=.62*(1.+.5*(r@risk))/self.n
                else:
                    self.weights[k]=.24*(.65+.7*(r@risk))/self.n
            elif d in (1,2):
                # Relative lateral tube. Ask for a contraction of the
                # outside distance vs. nominal free motion in one step.
                x=self.xyz[s,d]
                excess=(x.abs()-(.018 if d==1 else .010)).relu()
                scale=.006 if d==1 else .013
                cap=self.aux[s,2+d].abs()*.012*self.coeff[d,0]*self.J[s,d].norm(dim=1)*.60
                req=torch.minimum(excess*.012/DT,cap)
                self.offset[k]=r@req/scale
                self.M[k,s,d]=r*x.sign()/scale
                self.weights[k]=(.22 if d==1 else .24)/self.n
            else:
                # Mean push velocity must not fall materially below the
                # zero-residual command once touching / holding.
                self.offset[k]=-.0010/.004
                self.M[k,s,0]=-r/.004
                self.weights[k]=.38/self.n

    def velocity_delta(self,step):
        cmd=command(self.mu+self.U@step,*self.Args)
        return (self.J@(cmd[:,:7]-self.dpcmd[:,:7]).unsqueeze(-1)).squeeze(-1)*self.coeff[:,0]

    def residuals(self,step):
        if not self.desc:return step.new_empty(0)
        return self.offset+self.M.flatten(1)@self.velocity_delta(step).flatten()

    def linearize(self):
        z=torch.zeros(STATE_DIM+1,8,dtype=torch.float64,requires_grad=True)
        if not self.desc:return z.new_empty((0,*z.shape)),z.new_empty(0),z.new_empty(0)
        with torch.enable_grad():
            c=self.residuals(z)
            G=torch.stack([torch.autograd.grad(v,z,retain_graph=True)[0] for v in c])
        return G,c.detach(),self.weights

    def diagnose(self,step,ref):
        if not self.desc:return {}
        change=self.velocity_delta(step)-self.velocity_delta(ref)
        out={}
        for d,name in enumerate(['normal','y','z','recovery']):
            samples=[]
            for s,k,r,ep in self.desc:
                if k!=d:continue
                m=change[s,k if k<3 else 0]
                if k in (1,2):m=m*self.xyz[s,k].sign()
                samples.append(float(1000*(r@m)))
            if samples:out[name+'_vs_ref_mm_s']=sum(samples)/len(samples)
        return out

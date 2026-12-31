"""Training-only sampled short-horizon barriers. No call from policy.step().
The local derivative is calibrated by 3-tick interventions. Its offset is
the peak observed under the sampled action, never fed to the rollout actor.
"""
import torch
from p1.protocol import H,LIMIT,CBF_ALPHA
from p1.actuation import command

class Barriers:
    def __init__(self,episodes,model,dim):
        self.windows=[]
        self.anchors=0
        self.skipped=0
        self.dim=dim
        # Identify the first contact from the label, never to choose an executed action.
        for ep in episodes:
            rows=[r[0] for r in ep]
            onset=next((j+1 for j,r in enumerate(rows) if r['post_load']>.5),None)
            if onset is None:continue
            for phase,coeff in model.items():
                fit=coeff['normal']
                if not fit['enabled']:continue
                i=onset-int(phase)
                if i<0 or i+H>len(rows):continue
                seg=rows[i:i+3]
                if abs(seg[0]['gap'])>.03 or seg[0]['lateral']>.075:
                    self.skipped+=1;continue
                first=seg[0]['J'][0].double()
                if first.norm()<1e-5:continue
                unit=first/first.norm()
                # Probe samples add the same displacement on each of three ticks.
                # Average the change in the realized command along that same axis.
                W=torch.stack([s['state'] for s in seg]).double()
                U=torch.cat([W,torch.ones(len(seg),1)],dim=1)
                pack=[torch.stack([s[k] for s in seg]).double() for k in ['a','dp','q','lo','hi']]
                flag=torch.tensor([s['limited'] for s in seg],dtype=torch.bool)
                base=command(*pack,flag)
                peak=max(r['post_load'] for r in rows[i:i+H])
                # Discrete sampled barrier: min h over next H ticks >=
                # (1-alpha)*h_now, where h=(limit-margin-F)/limit.
                # Allow explicit slack. Offset labels used only after the rollout.
                margin=min(1.5,.5+fit['spread_N'])
                h_now=(LIMIT-margin-seg[0]['load'])/LIMIT
                risk=(min(peak,3*LIMIT)+margin-LIMIT)/LIMIT+(1-CBF_ALPHA)*h_now
                # Protect progress even if a short window has low risk.
                self.windows.append((U,pack,flag,base,unit,risk,fit['slope_N_per_rad'],
                                     max(0.,coeff['progress_per_rad'])))
                self.anchors+=int(risk>0)
        self.scale=max(len(episodes),1)

    def residuals(self,step):
        values=[]
        for U,pack,flag,base,axis,risk,slope,progress in self.windows:
            sample,*args=pack
            candidate=command(sample+U@step,*args,flag)
            move=((candidate-base)[:,:7]@axis).mean()
            # Force response normalized by 10 N, progress response by 1 mm.
            # Penalize losing >0.1 mm per event as a separate soft constraint.
            values.extend([risk+slope*move/LIMIT,-.10-progress*move/.001])
        return torch.stack(values) if values else step.new_empty((0,))

    def linearize(self):
        z=torch.zeros(self.dim+1,8,dtype=torch.float64,requires_grad=True)
        if not self.windows:
            return z.new_empty((0,*z.shape)),z.new_empty(0),z.new_empty(0)
        with torch.enable_grad():
            c=self.residuals(z)
            G=torch.stack([torch.autograd.grad(v,z,retain_graph=True)[0] for v in c])
        w=torch.tensor([.20,.045],dtype=z.dtype).repeat(len(self.windows))/self.scale
        return G,c.detach(),w

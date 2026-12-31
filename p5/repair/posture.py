"""Candidate Actor bases in pre-command observations, evaluated only on old training plans."""
import torch
from torch.nn import functional as F
from p5.repair.geometry import forward
from p5.features import normal_fit

EXTRA=('pose','slow','combined','backoff','full')
OPTIONS=('recorded','repeat','reference','ref_repeat',*EXTRA)
def changes(X,aux,J):
    """Latent basis vectors. Nothing here is applied after action decoding."""
    q=X[...,128:136]
    _,rot,W,_=forward(q)
    basic=(X.ndim==1)
    if basic:
        X=X[None];q=q[None];J=J[None];aux=aux[None];rot=rot[None];W=W[None]
    c=lambda x:x.clamp(0.,1.)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    off_y=X[:,166].abs()*.075
    off_z=X[:,167].abs()*.05
    align=torch.maximum(c((off_y-.038)/.030),c((off_z-.014)/.020))
    # Orientation control. y is the gripper closing axis, z the approach axis.
    y,z=rot[:,:,1],rot[:,:,2]
    n=torch.zeros_like(y)
    n[:,0]=1.
    up=torch.zeros_like(y)
    up[:,2]=1.
    omega=torch.linalg.cross(z,n)-.85*y[:,2:3]*torch.linalg.cross(y,up)
    eye=torch.eye(3,dtype=J.dtype,device=J.device)
    pinv=torch.linalg.solve(J@J.transpose(1,2)+.0008*eye,J)
    N=torch.eye(7,dtype=J.dtype,device=J.device)-J.transpose(1,2)@pinv
    proj=W@N
    delta=proj.transpose(1,2)@torch.linalg.solve(proj@proj.transpose(1,2)+.035*eye,omega[...,None])
    delta=delta.squeeze(-1)
    pose_axis=delta/delta.norm(dim=-1,keepdim=True).clamp_min(.55)
    normal=F.normalize(pinv[:,0],dim=1)
    bend=c((y[:,2].abs()-.20)/.43)
    facing=c((.945-z[:,0])/.20)
    tilt=torch.maximum(bend,facing)
    press=c((.0048-p)/.0035)
    near=c((.100-gap)/.032)*c((gap+.023)/.018)*press
    impact=c((.044-gap)/.026)*c((gap+.015)/.014)*press
    off=torch.maximum(tilt,align)
    speed=c((sp-.055)/.078)
    orientation=near*tilt
    brake=impact*off*speed
    # When the tool went past the button plane with a large offset and no
    # depression, lateral steering can wedge the palm into the fixture.
    dev=torch.maximum(c((off_y-.048)/.034),c((off_z-.022)/.022))
    fixture=X[:,147].clamp(0.,1.)
    danger=torch.maximum(c((load-.5)/4.),fixture)
    approach=c((sp+.016)/.028)
    overshoot=c((-gap+.006)/.024)*c((gap+.12)/.03)*press
    withdraw=overshoot*dev*(.32+.68*torch.maximum(approach,danger))
    # Also constrain repeated large DP moves near a grazing contact. The
    # limits on the action space, the raw DP and the speed gate are unchanged.
    mismatch=c((X[:,136:143].norm(dim=-1)-.25)/.40)
    slow_reach=near*off*mismatch*approach
    def latent(a,d,s):
        return torch.cat([a[:,None]*d,s[:,None]],1)
    pose=latent(1.05*orientation,pose_axis,torch.zeros_like(tilt))
    slow=latent(-.26*brake,normal,-.49*brake-.36*slow_reach)
    leave=latent(-1.45*withdraw,normal,-1.40*withdraw)
    results=dict(pose=pose,slow=slow,combined=pose+slow,backoff=leave,full=pose+slow+leave)
    return {k:(v[0] if basic else v) for k,v in results.items()}

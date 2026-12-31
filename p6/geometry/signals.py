"""Features before decoding. q, dq, relative pose and the current DP target only.
The target box is an approximation, not a contact or force oracle.
"""
from functools import lru_cache
import torch
from p5.repair.geometry import forward
from p6.geometry.assets import assets
from p2.features import OFFSETS

@lru_cache(None)
def constants(t):
    A=assets()
    return torch.tensor([A['left'],A['right']]),torch.tensor(A[t]),torch.tensor(A['fixture'])

def measures(t,q,vel,xyz,progress,obj,dp):
    assert q.ndim==2 and q.shape[1]==8 and vel.shape==(len(q),7) and xyz.shape==(len(q),3)
    _,R,W,J=forward(q)
    hull,half,ledge=[v.to(q) for v in constants(t)]
    c=xyz.clone()
    if t=='press':c[:,0]-=progress
    d=q[:,7].clamp(0.,.04)
    ax=R[:,:,1];heading=R[:,:,2]
    # x forward along the approach. Signed distance to the front face is
    # positive ahead of impact. The other axes are tangential.
    rel=(hull.flatten(0,1)[None]@R.transpose(1,2)).view(len(q),2,-1,3)
    sign=q.new_tensor([1.,-1.])[None,:,None,None]
    rel=rel+sign*ax[:,None,None,:]*d[:,None,None,None]
    pts=rel+c[:,None,None]
    m=pts[:,:,:,1:].abs()-half[1:]
    g=-pts[:,:,:,0]-half[0]
    # Max of signed half-space excesses. A vertex close to the front but
    # far to the side is not near a front-face impact.
    dist=torch.maximum(g,m.amax(-1))
    rows=torch.arange(len(q),device=q.device)
    left_right=dist.amin(-1)
    top=pts[:,:,:,0].argmax(-1)
    at=pts.gather(2,top[:,:,None,None].expand(-1,2,1,3)).squeeze(2)
    edge=half[1:]-at[:,:,1:].abs()
    at_line=pts[:,:,:,0].flatten(1).argmax(-1)
    lead_pt=pts.flatten(1,2)[rows,at_line]
    lead_offset=lead_pt-c
    edge_yz=half[1:]-lead_pt[:,1:].abs()
    velocity=J@vel.unsqueeze(-1)
    omega=(W@vel.unsqueeze(-1)).squeeze(-1)
    v=velocity.squeeze(-1)
    vtip=v+torch.linalg.cross(omega,lead_offset)
    # Angular rates are current observations. A first-order estimate ignores
    # relative finger extension motion (both pads share a single opening).
    u=dp[:,:7]-q[:,:7]
    D=(J@u.unsqueeze(-1)).squeeze(-1)
    moment=(W@u.unsqueeze(-1)).squeeze(-1)
    Dtip=D+torch.linalg.cross(moment,lead_offset)
    velocity_actual=vtip[:,0]-obj
    lead=-lead_pt[:,0]-half[0]
    nominal=-c[:,0]-OFFSETS[t]
    border=(edge_yz.amin(1)*1000)
    crossing=at[:,:,0].max(1).values-at[:,:,0].min(1).values
    if t=='press':
        shelf=torch.maximum(ledge[0,0]-xyz[:,0,None,None]-rel[:,:,:,0],xyz[:,2,None,None]+rel[:,:,:,2]-ledge[1,2])
        platform=-shelf.flatten(1).amin(-1)
    else:
        platform=-m[:,:,:,1].amin((1,2))
    base=dict(speed=v[:,0]-obj,dp_drive=D[:,0],height=c[:,2],side=c[:,1],gap=nominal,
              cross_speed=v[:,1:].norm(dim=1),height_drive=D[:,2]*c[:,2].sign(),side_drive=D[:,1]*c[:,1].sign())
    wrist=dict(tilt=ax[:,2].abs(),heading=heading[:,0],skew=ax[:,0].abs(),
               arm_rate=omega.norm(dim=1),turn=moment.norm(dim=1),opening=d)
    shape=dict(gap_lead=lead,gap_shape=left_right.amin(1),gap_split=crossing,tip_speed=velocity_actual,
               tip_drive=Dtip[:,0],tip_side_speed=vtip[:,1:].norm(dim=1),
               edge=border*.001,edge_y=edge_yz[:,0],edge_z=edge_yz[:,1],
               edge_best=edge.amin(-1).amax(1),edge_worst=edge.amin(-1).amin(1),shelf=platform,
               pad_height=lead_pt[:,2],pad_side=lead_pt[:,1],
               predicted_y=lead_pt[:,1]+.067*vtip[:,1],predicted_z=lead_pt[:,2]+.067*vtip[:,2])
    dct=dict(**base,**wrist,**shape)
    assert all(z.shape==(len(q),) and torch.isfinite(z).all() for z in dct.values())
    return dct

def pack(t,signals,warn,rawrisk,object_risk,sp):
    f=signals
    a=lambda k:f[k].abs()
    c=lambda v:v.clamp(-3.,3.)
    # The same common and nested features on every fold. None include
    # trajectory phase labels or the sequence's time to first contact.
    base=torch.stack([f['gap']/.022,f['speed']/.12,f['dp_drive']/.03,
        a('height')/.030,a('side')/.050,f['height_drive']/.02,f['side_drive']/.02,
        f['cross_speed']/.12,sp/.10,warn,rawrisk,object_risk],-1)
    wrist=torch.stack([f['tilt'],1.-f['heading'],f['skew'],f['arm_rate']/1.5,
                        f['turn']/.15,f['opening']/.02],-1)
    box=torch.stack([f['gap_lead']/.020,f['gap_shape']/.020,f['gap_split']/.012,f['tip_speed']/.12,
        f['tip_drive']/.03,f['tip_side_speed']/.12,f['edge']/.02,f['edge_best']/.02,
        f['edge_worst']/.02,f['shelf']/.035,a('predicted_y')/.05,a('predicted_z')/.03],-1)
    result=c(torch.cat([base,wrist,box],dim=1))
    assert result.shape[1]==30
    return result

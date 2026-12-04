"""Notebook-derived research components. The original notebooks remain authoritative.
Prototype injection is nonpersistent to preserve the original checkpoint keys.
This module is a CPU-testable refactor, not a new trained model.
"""
import hashlib
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode
from PIL import Image, ImageFilter, ImageEnhance

class Raw(Dataset):
    def __init__(self,ds,lu,keys,kind='clean',external=False): self.ds,self.lu,self.keys,self.kind,self.external=ds,lu,keys,kind,external
    def __len__(self): return len(self.keys)
    def __getitem__(self,i):
        k=self.keys[i]; im,t=self.ds[self.lu[k]]; m=t if self.external else t[1]
        im=TF.resize(im.convert('RGB'),[224,224],antialias=True); m=np.array(TF.resize(m,[224,224],interpolation=InterpolationMode.NEAREST))
        rng=np.random.default_rng(int(hashlib.sha256((k+self.kind).encode()).hexdigest()[:8],16))
        if self.kind=='noise': im=Image.fromarray(np.uint8(np.clip(np.array(im).astype(float)+rng.normal(0,30,(224,224,3)),0,255)))
        elif self.kind=='blur': im=im.filter(ImageFilter.GaussianBlur(4))
        elif self.kind=='contrast': im=ImageEnhance.Contrast(im).enhance(.25)
        elif self.kind=='motion': im=Image.fromarray(np.uint8(np.mean([np.roll(np.array(im).astype(float),j,axis=1) for j in range(-8,9)],axis=0)))
        elif self.kind=='pixelate': im=im.resize((28,28),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.NEAREST)
        if self.external: m=np.where(m==255,3,np.where(np.isin(m,[8,12]),1,2))
        assert np.isin(m,[1,2,3]).all()
        return TF.to_tensor(im),torch.from_numpy(m.copy()),k

class Sara(nn.Module):
    def __init__(self,variant,prototype=None):
        super().__init__(); self.variant=variant; self.fusion=variant!='last'; self.use_proto=variant in ['prototype','full','no_boundary','no_consistency']; self.use_boundary=variant in ['boundary','prototype','full','no_prototype','no_consistency']; self.use_consistency=variant in ['full','no_boundary','no_prototype'];
        if self.use_proto and (prototype is None or tuple(prototype.shape)!=(2,384)):
            raise ValueError("Prototype-enabled variants require a 2x384 training-only prototype")
        self.register_buffer("prototype", prototype, persistent=False)
        self.proj=nn.ModuleList([nn.Conv2d(384,64,1) for _ in range(4 if self.fusion else 1)]); self.gate=nn.Parameter(torch.zeros(len(self.proj))); self.net=nn.Sequential(nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1)); self.beta=nn.Parameter(torch.tensor(0.)) if self.use_proto else None
    def forward(self,x):
        zz=x if self.fusion else x[:,-1:]; a=sum(w*p(zz[:,i]) for i,(w,p) in enumerate(zip(self.gate.softmax(0),self.proj))); a=self.net(a)
        if self.use_proto:
            sim=torch.einsum('bchw,kc->bkhw',F.normalize(x[:,-1],dim=1),self.prototype); a=a+self.beta.tanh()*(sim[:,0:1]-sim[:,1:2])
        return F.interpolate(a,(224,224),mode='bilinear',align_corners=False).squeeze(1)

class OldHead(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(384,64,1),nn.GroupNorm(8,64),nn.ReLU(),nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU(),nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(8,32),nn.ReLU(),nn.Conv2d(32,1,1))
    def forward(self,x): return F.interpolate(self.net(x),(224,224),mode='bilinear',align_corners=False).squeeze(1)

def stats(p,m):
    a=p>0.5; b=m==1; v=m!=3; i=(a&b&v).sum((1,2)); u=((a|b)&v).sum((1,2)); den=((a&v).sum((1,2))+b.sum((1,2)))
    strict_i=(a&b).sum((1,2)); strict_u=(a|b).sum((1,2)); edge=lambda q: (F.max_pool2d(q.float()[:,None],3,1,1)+F.max_pool2d(-q.float()[:,None],3,1,1)).squeeze(1)>0
    pe,te=edge(a),edge(b); dil=lambda q:F.max_pool2d(q.float()[:,None],5,1,2).squeeze(1)>0
    pr=(pe&dil(te)).sum((1,2))/pe.sum((1,2)).clamp_min(1); re=(te&dil(pe)).sum((1,2))/te.sum((1,2)).clamp_min(1)
    return dict(inter=i,union=u,den=den,iou=i/u.clamp_min(1),dice=2*i/den.clamp_min(1),strict_iou=strict_i/strict_u.clamp_min(1),boundary_f1=2*pr*re/(pr+re).clamp_min(1e-8))

def loss(z,m,boundary):
    y=(m==1).float(); v=(m!=3).float(); p=z.sigmoid(); w=v
    if boundary:
        # Hard foreground target plus trimap band as soft 0.5 target, lower weight.
        y=y+.5*(m==3); w=v+.25*(m==3)
    b=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*w).sum()/w.sum().clamp_min(1)
    d=1-((2*(p*y*w).sum((1,2))+1)/(((p+y)*w).sum((1,2))+1)).mean()
    if boundary:
        edge=lambda q: F.max_pool2d(q[:,None],3,1,1).squeeze(1)+F.max_pool2d(-q[:,None],3,1,1).squeeze(1)
        b=b+.2*(edge(p)-edge((m==1).float())).abs().mean()
    return b+d

def normalize(x):
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std

@torch.no_grad()
def extract_features(encoder,x,master=False):
    """Use the correct feature path for each checkpoint family."""
    if x.ndim!=4 or tuple(x.shape[-2:])!=(224,224):
        raise ValueError("Expected NCHW 224x224 RGB images")
    ctx=torch.autocast("cuda",dtype=torch.float16) if x.is_cuda else nullcontext()
    with ctx:
        out=encoder(pixel_values=normalize(x),output_hidden_states=not master)
    def grid(t): return t[:,1:].transpose(1,2).reshape(len(x),384,16,16).float()
    if master:
        return F.interpolate(grid(out.last_hidden_state),(16,16),mode="bilinear",align_corners=False)
    return torch.stack([grid(out.hidden_states[i]) for i in (3,6,9,12)],1)

def followup_objective(head,clean_features,mask,mode,augmented_features=None):
    """Exact final follow-up objective; augmentation/consistency share a head.
    'last' is an architecturally different clean control, not an augmentation-only ablation.
    """
    if mode not in ("last","augmentation","consistency"):
        raise ValueError("Unknown mode")
    z=head(clean_features)
    value=loss(z,mask,head.use_boundary)
    if mode!="last":
        if augmented_features is None:
            raise ValueError("Augmented features required")
        za=head(augmented_features)
        value=value+.5*loss(za,mask,head.use_boundary)
        if mode=="consistency":
            value=value+.2*F.mse_loss(za.sigmoid(),z.sigmoid().detach())
    return value

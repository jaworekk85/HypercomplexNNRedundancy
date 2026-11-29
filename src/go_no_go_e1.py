"""FIT-only E1 selectors. S6 refits each candidate; no Schur/inverse updates."""
import ast
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cnn_training import prepare_batch
from src.compression import multilayer as old
from src.compression.internal_merging import select_pairs
from src.compression.component_reassembly import project_hamilton_kernel
from src.compression.direct_consumer import q_normal_equations,theta,kernel_of,solve_centered,sse
from src.compression.quaternion_channels import component_indices
from src.models.quaternion_conv_torch import QuaternionConv2d,hamilton_kernel
from src.go_no_go_compensation import ROOT,grail_map,bn_masks,parent_bank


def keep_top(scores,fraction):
    return sorted(sorted(range(len(scores)),key=lambda u:(-float(scores[u]),u))[:len(scores)-round(len(scores)*fraction)])


def pair_records(gram,energy):
    """Moment form of existing unregularized full-map pair reconstruction score."""
    width=len(energy);m=np.asarray(gram).reshape(4,width,4,width).transpose(1,0,3,2)
    records=[]
    for keeper in range(width):
        g=m[keeper,:,keeper]
        for victim in range(width):
            if keeper==victim:continue
            rhs=m[keeper,:,victim]
            fit=np.linalg.lstsq(g,rhs,rcond=None)[0]
            error=max(0.,float(np.trace(m[victim,:,victim])-2*np.sum(fit*rhs)+np.trace(fit.T@g@fit)))/4
            records.append({'keeper':keeper,'victim':victim,'fit_selection_score':error*float(energy[victim])})
    return records


def pair_mask(records,width,count):
    """Reuse disjoint pair selector in successive surviving rounds above50%."""
    remaining=set(range(width));victims=[]
    while len(victims)<count:
        need=min(count-len(victims),len(remaining)//2)
        selected=select_pairs([r for r in records if r['keeper'] in remaining and r['victim'] in remaining],need)
        removed=[r['victim'] for r in selected];remaining.difference_update(removed);victims+=removed
    return sorted(remaining)


@torch.no_grad()
def wanda_scores(parent,images,mean,std,batch):
    """Execute official ResNet18 Wanda row formula, sum four output scores/unit."""
    path=ROOT/'.cache/third_party/grail/grail-vision/compression/wanda_prune.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ResNet18_WandaPruning')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_wanda_scores_conv')
    space={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),space)
    layers=[old.producer(parent,s)[0] for s in old.sites(parent)];energies=[None]*len(layers);handles=[]
    for i,layer in enumerate(layers):
        def hook(module,args,i=i):
            value=args[0].double().square().sum((0,2,3)).cpu()
            energies[i]=value if energies[i] is None else energies[i]+value
        handles.append(layer.register_forward_pre_hook(hook))
    try:
        for x in images.split(batch):parent(prepare_batch(x,mean,std))
    finally:
        for h in handles:h.remove()
    result=[]
    for layer,energy in zip(layers,energies):
        weights=hamilton_kernel(layer.kernel).detach().cpu().double()
        rows=space[fn.name](SimpleNamespace(beta_row=.5),weights,energy.sqrt().clamp_min(1e-8))
        result.append(rows.reshape(4,-1).sum(0).numpy())
    return result


def basic_masks(parent,bank,fraction,selector,seed,draw=0,taylor=None,wanda=None):
    if selector=='S1':return bn_masks(parent,fraction)
    result=[]
    for i,site in enumerate(old.sites(parent)):
        conv,_=old.producer(parent,site);width=conv.out_channels
        if selector=='S0':
            rng=np.random.default_rng(seed+71000+draw*1000+i*100)
            scores=rng.random(width)
        elif selector=='S2':scores=conv.kernel.detach().cpu().double().square().sum((0,2,3,4)).sqrt().numpy()
        elif selector=='S3':scores=bank['fit'][i]['gram'].diag().numpy().reshape(4,width).sum(0)
        elif selector=='S4':
            records=pair_records(bank['fit'][i]['gram'],old.consumer_energy(parent,site))
            result.append(pair_mask(records,width,round(width*fraction)));continue
        elif selector=='S5':scores=taylor['sites'][i]['scores']
        elif selector=='S7':scores=wanda[i]
        else:raise ValueError(selector)
        result.append(keep_top(scores,fraction))
    return result


@torch.no_grad()
def patch_statistics(current,site,targets,images,mean,std,batch):
    layer=old.consumer(current,site);rows={'g':None,'b':None,'yy':0.,'start':0}
    def hook(module,args,output):
        x=args[0];y=targets[rows['start']:rows['start']+len(x)].to(x.device)
        if isinstance(module,nn.Linear):
            x=x.double();y=(y-module.bias).double() if module.bias is not None else y.double()
        else:
            x=F.unfold(x,module.kernel.shape[-2:],padding=module.padding,stride=module.stride)
            x=x.transpose(1,2).reshape(-1,x.shape[1]).double()
            y=y.permute(0,2,3,1).reshape(-1,y.shape[1]).double()
        g,b=(x.T@x).cpu().numpy(),(x.T@y).cpu().numpy()
        rows['g']=g if rows['g'] is None else rows['g']+g
        rows['b']=b if rows['b'] is None else rows['b']+b
        rows['yy']+=float(y.square().sum())
    handle=layer.register_forward_hook(hook)
    try:
        for start in range(0,len(images),batch):
            rows['start']=start;current(prepare_batch(images[start:start+batch],mean,std))
    finally:handle.remove()
    return rows


def restricted_statistics(stats,kept,width,kernel_area,outputs,quaternion):
    ids=np.asarray(component_indices(kept,width))
    ids=(ids[:,None]*kernel_area+np.arange(kernel_area)[None,:]).reshape(-1)
    g,b=stats['g'][np.ix_(ids,ids)],stats['b'][ids]
    if quaternion:g,b=q_normal_equations(g,b,outputs)
    return g,b,stats['yy']


def prior_for(source,gram,kept,alpha):
    b=grail_map(gram,component_indices(kept,len(gram)//4),alpha)
    if isinstance(source,nn.Linear):return (source.weight.detach().cpu().double()@b).numpy().T
    w=hamilton_kernel(source.kernel).detach().cpu().double()
    merged=torch.einsum('oihw,ik->okhw',w,b)
    return theta(project_hamilton_kernel(merged).numpy())


@torch.no_grad()
def greedy_direct_masks(parent,bank,images,mean,std,fraction,alpha,batch,progress=lambda **k:None):
    """Shallow-to-deep local backward elimination with explicit candidate solves.

    First250FIT images fit each candidate; last250 score the fixed original
    consumer outputs. Earlier selected sites carry their inner-FIT direct fits;
    future sites remain full width. Sufficient statistics avoid redundant image
    passes but every candidate uses a new ridge solve, not a Schur fast path.
    The final six-mask model is refitted on all500FIT by the common C_direct.
    """
    if len(images)!=500:raise ValueError('S6 requires the registered500FIT images')
    inner,outer=images[:250],images[250:]
    inner_bank=parent_bank(parent,{'fit':inner},mean,std,batch,splits=('fit',))
    current=deepcopy(parent).eval();masks=[];trace=[]
    for i,site in enumerate(old.sites(parent)):
        source=old.consumer(parent,site);layer=old.consumer(current,site);width=old.units(parent,site)
        target=bank['fit'][i]['outputs']
        fit=patch_statistics(current,site,target[:250],inner,mean,std,batch)
        hold=patch_statistics(current,site,target[250:],outer,mean,std,batch)
        quaternion=isinstance(layer,QuaternionConv2d)
        area=layer.kernel.shape[-1]**2 if quaternion else 1
        outputs=layer.out_channels if quaternion else layer.out_features
        remaining=list(range(width));best_values=None
        for step in range(round(width*fraction)):
            best=None
            for victim in remaining:
                kept=[u for u in remaining if u!=victim]
                g,b,yy=restricted_statistics(fit,kept,width,area,outputs,quaternion)
                prior=prior_for(source,inner_bank['fit'][i]['gram'],kept,alpha)
                values,audit=solve_centered(g,b,yy,prior,alpha)
                hg,hb,hyy=restricted_statistics(hold,kept,width,area,outputs,quaternion)
                error=sse(hg,hb,hyy,values)
                if best is None or (error,victim)<best[:2]:best=(error,victim,kept,values,audit)
            error,victim,remaining,best_values,audit=best
            trace.append({'site_index':i,'step':step+1,'removed_unit':victim,'remaining':remaining,
                          'outer_FIT_consumer_sse':error,'candidate_fresh_solves':len(remaining)+1})
            progress(site=i,step=step+1,total=round(width*fraction))
        current=old.compact_site(current,site,remaining).eval();layer=old.consumer(current,site)
        if quaternion:layer.kernel.copy_(torch.as_tensor(kernel_of(best_values,tuple(layer.kernel.shape))).to(layer.kernel))
        else:layer.weight.copy_(torch.as_tensor(best_values.T).to(layer.weight))
        masks.append(remaining)
    return masks,{'trace':trace,'fit_inner_images':250,'fit_outer_images':250,
                  'CHECK_used':False,'true_labels_used':False,'fast_inverse_updates':False,
                  'fresh_candidate_solves':sum(r['candidate_fresh_solves'] for r in trace)}

"""Conventional CNN6 controls at exact QNN compact parameter budgets."""
import itertools
import math
import statistics

import torch

from src.compression import multilayer as old
from src.go_no_go_compensation import plain,grail_model
from src.attribution_ablation import factorial_fit
from src.models.cifar_cnn_torch import CifarCNN
from src.models.eurosat_cnn import FourBandCNN


def make_real(dataset,config):
    cls=CifarCNN if dataset=='cifar' else FourBandCNN if dataset=='eurosat' else None
    if cls is None:raise ValueError(dataset)
    return cls('real',config['quaternion_widths'],config['real_widths'],config['dropout'])


def parameter_count(widths,inputs,classes=10):
    return 9*sum(a*b for a,b in zip((inputs,)+tuple(widths[:-1]),widths))+2*sum(widths)+classes*widths[-1]+classes


def matched_widths(source_widths,inputs,fraction,target,radius=2,classes=10):
    nominal=tuple(round(n*(1-fraction)) for n in source_widths)
    candidates=itertools.product(*(range(max(1,w-radius),min(n,w+radius)+1) for w,n in zip(nominal,source_widths)))
    def key(widths):
        distance=sum(((w-v)*64/n)**2 for w,v,n in zip(widths,nominal,source_widths))
        return abs(parameter_count(widths,inputs,classes)-target),distance,widths
    result=min(candidates,key=key)
    if parameter_count(result,inputs,classes)!=target:raise ValueError('No exact budget match in registered width search')
    return result


def masks_for_widths(parent,widths):
    if parent.kind!='real':raise ValueError('Scalar-channel mask requires a real parent')
    result=[]
    for site,count in zip(old.sites(parent),widths):
        conv,bn=old.producer(parent,site)
        scores=bn.weight.detach().cpu().double().abs()
        if not 1<=count<=conv.out_channels:raise ValueError('Invalid scalar width')
        selected=sorted(range(conv.out_channels),key=lambda i:(-float(scores[i]),i))[:count]
        result.append(sorted(selected))
    return result


def fit_real(parent,masks,bank,inputs,tensors,mean,std,method,alpha=.001,batch=100):
    if parent.kind!='real':raise ValueError('Real-valued controls only')
    if method=='C_none':return plain(parent,masks),[]
    if method=='official_GRAIL':return grail_model(parent,masks,bank,False,alpha)
    if method not in ('sequential_GRAIL','sequential_dense_direct'):raise ValueError(method)
    objective='activation' if method=='sequential_GRAIL' else 'output'
    model,audit=factorial_fit(parent,masks,bank,inputs,tensors,mean,std,objective,'dense',True,alpha,batch)
    for row in audit:
        row['Hamilton_projection_used']=False
        if objective=='output':row['ridge_center']='official_nonsequential_GRAIL_real'
    return model,audit


def midranks(values):
    return [1+sum(other<x for other in values)+(sum(other==x for other in values)-1)/2 for x in values]


def rank_correlation(initial,final):
    a,b=midranks(initial),midranks(final)
    aa,bb=statistics.fmean(a),statistics.fmean(b)
    numerator=sum((x-aa)*(y-bb) for x,y in zip(a,b))
    denominator=math.sqrt(sum((x-aa)**2 for x in a)*sum((y-bb)**2 for y in b))
    return numerator/denominator if denominator else None


def reversal(left0,right0,left30,right30):
    initial,final=left0-right0,left30-right30
    return {'difference_0_pp':100*initial,'difference_30_pp':100*final,
            'positive_then_negative':initial>0 and final<0,
            'negative_then_positive':initial<0 and final>0,
            'strict_rank_reversal':initial*final<0}

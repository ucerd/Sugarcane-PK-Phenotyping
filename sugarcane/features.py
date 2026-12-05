"""HOG, uniform LBP, SFTA-style texture and frozen ImageNet ResNet-50."""
import numpy as np
import cv2
from skimage.feature import hog
from skimage.filters import threshold_multiotsu
from .preprocess import read_rgb, geometry, preprocess
from .data import resolve, REPRESENTATIONS


def fractal_dimension(mask):
    """Box-counting slope on binary boundary using power-of-two grids."""
    boundary = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3,3),np.uint8)).astype(bool)
    counts, sizes = [], []
    s=2
    while s <= min(mask.shape)//2:
        h,w = mask.shape
        p = np.pad(boundary, ((0,(-h)%s),(0,(-w)%s)))
        count = p.reshape(p.shape[0]//s,s,p.shape[1]//s,s).any(axis=(1,3)).sum()
        if count>0:
            sizes.append(s); counts.append(count)
        s*=2
    return float(-np.polyfit(np.log(sizes),np.log(counts),1)[0]) if len(sizes)>1 else 0.

def sfta_masks(gray, n_thresholds=4):
    """Four above-threshold masks and four lower/intermediate bands; 24 descriptors.

    The paper does not specify SFTA threshold count or box counting details.
    This is a deterministic SFTA-style reimplementation, not original MATLAB source.
    """
    quantized = gray // 8  # 32 intensity bins for tractable multi-Otsu
    unique = np.unique(quantized)
    if len(unique) >= n_thresholds+1:
        thresholds = threshold_multiotsu(quantized, classes=n_thresholds+1).astype(int)*8+7
    else:
        thresholds = np.quantile(gray, np.arange(1,n_thresholds+1)/(n_thresholds+1))
    masks = [gray>t for t in thresholds]
    masks += [gray<=thresholds[0]] + [(gray>lo)&(gray<=hi) for lo,hi in zip(thresholds[:-1],thresholds[1:])]
    return masks

def sfta(gray, n_thresholds=4):
    values=[]
    for m in sfta_masks(gray,n_thresholds):
        values.extend([fractal_dimension(m), float(gray[m].mean()) if m.any() else 0., float(m.mean())])
    return np.asarray(values,dtype=np.float32)

# 58 uniform 8-bit patterns plus one non-uniform bin, not rotation invariant.
def lbp_lookup():
    lut=np.full(256,58,dtype=np.uint8)
    uniform=[v for v in range(256) if sum(((v>>i)&1)!=((v>>((i+1)%8))&1) for i in range(8))<=2]
    lut[uniform]=np.arange(len(uniform),dtype=np.uint8)
    return lut

LBP_LUT=lbp_lookup()
def lbp_codes(gray):
    g=np.pad(gray,1,mode="edge"); h,w=gray.shape
    code=np.zeros(gray.shape,dtype=np.uint8)
    for bit,(dy,dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        code |= ((g[1+dy:1+dy+h,1+dx:1+dx+w]>=gray).astype(np.uint8)<<bit)
    return LBP_LUT[code]

def handcrafted(rgb, lbp_grid=1):
    if lbp_grid!=1: raise ValueError("Paper profile uses a single 59-bin histogram")
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h=hog(gray,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm="L2-Hys",feature_vector=True)
    hist=np.bincount(lbp_codes(gray).ravel(),minlength=59).astype(float)
    return np.asarray(h,np.float32),np.asarray(hist/hist.sum(),np.float32),sfta(gray)

def deep_features(root, rows, batch_size=32, device="auto", raw=False):
    try:
        import torch
        from torchvision.models import resnet50, ResNet50_Weights
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install compatible torch/torchvision with pip install -e '.[deep]'") from exc
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device)
    weights=ResNet50_Weights.IMAGENET1K_V1
    net=resnet50(weights=weights)
    net.fc=torch.nn.Identity()
    net=net.eval().to(dev)
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    result=[]
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            batch=[]
            for row in rows[start:start+batch_size]:
                rgb=geometry(read_rgb(resolve(root,row["relative_path"])),row)
                rgb=cv2.resize(rgb,(224,224)) if raw else preprocess(rgb,224)
                batch.append(rgb)
            x=torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float()/255
            result.append(net(((x-mean)/std).to(dev)).cpu().numpy())
    return np.concatenate(result)

def extract(root, df, size=64, lbp_grid=1, deep=True, batch_size=32, device="auto", raw=False):
    if size<16 or size%8 or lbp_grid!=1:
        raise ValueError("Size must be a multiple of 8 >=16 and grid must equal 1")
    rows=df.to_dict("records")
    h,l,s=[],[],[]
    for i,row in enumerate(rows):
        rgb=geometry(read_rgb(resolve(root,row["relative_path"])),row)
        rgb=cv2.resize(rgb,(size,size)) if raw else preprocess(rgb,size)
        a,b,c=handcrafted(rgb,lbp_grid)
        h.append(a); l.append(b); s.append(c)
        if (i+1)%250==0: print(f"Extracted {i+1}/{len(rows)}",flush=True)
    features=dict(HOG=np.stack(h),LBP=np.stack(l),SFTA=np.stack(s))
    features["HOG+LBP+SFTA"]=np.concatenate(list(features.values()),axis=1)
    if deep:
        features["ResNet-50"]=deep_features(root,rows,batch_size,device,raw)
    return features

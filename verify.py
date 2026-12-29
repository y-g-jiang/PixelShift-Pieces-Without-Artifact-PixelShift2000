"""Recheck native patches with Python, NumPy and opencv-python-headless."""
import numpy as np
import cv2
import csv, hashlib, json
from itertools import combinations, groupby
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DYX=((0,0),(-1,0),(-1,1),(0,1))
CFA=((0,0),(0,1),(1,0),(1,1))
PAIRS=list(combinations(range(4),2))
NAMES=[str(a+1)+str(b+1) for a,b in PAIRS]
DESIGN=np.asarray([np.eye(4)[b]-np.eye(4)[a] for a,b in PAIRS])[:,1:]
PROJ=DESIGN@np.linalg.pinv(DESIGN)
SIGMA=2.6
VERSION=1
INNER=np.s_[6:-6:2,6:-6:2]
WIDTH,HEIGHT=144,104


def kernel(offset,sigma=SIGMA):
    r=np.arange(-7,8,dtype=float)*2-offset
    g=np.exp(-.5*(r/sigma)**2)
    g/=g.sum()
    grad=g*r/(sigma**2)
    grad-=g*grad.sum()
    return g.astype("f"),grad.astype("f")


WEIGHTS=[kernel(.5-p) for p in (0,1)]
def filtered(plane,shift=None):
    data,py,px=plane
    if shift is None:
        kx,dx=WEIGHTS[px]
        ky,dy=WEIGHTS[py]
    else:
        kx,_=kernel(.5-px+shift[0])
        ky,_=kernel(.5-py+shift[1])
    image=cv2.sepFilter2D(data,-1,kx,ky)[INNER].ravel()
    if shift is not None:
        return image
    gx=cv2.sepFilter2D(data,-1,dx,ky)[INNER].ravel()
    gy=cv2.sepFilter2D(data,-1,kx,dy)[INNER].ravel()
    return np.stack([image,gx,gy])


def features(grid):
    channels=np.array([[filtered(p) for p in f] for f in grid])
    return np.stack([(channels[:,1]+channels[:,2])*.5,channels[:,0],channels[:,3]]),channels


def fits(first,second):
    # One independent local brightness scale and offset per pair and colour.
    mean=.5*(first+second)
    delta=first[...,0,:]-second[...,0,:]
    obs=np.concatenate((mean,delta[...,None,:]),axis=-2).astype(np.float64)
    obs-=obs.mean(axis=-1,keepdims=True)
    gram=obs@obs.swapaxes(-1,-2)/obs.shape[-1]
    light=gram[...,0,0]
    v=gram[...,1:,0]
    cond=gram[...,1:,1:]-v[...,None]*v[...,None,:]/np.maximum(light[...,None,None],1e-9)
    mat=cond[...,:2,:2]
    eig=np.linalg.eigvalsh(mat)
    disp=np.linalg.solve(mat+np.eye(2)*1.e-7,cond[...,:2,2:3])[...,0]
    ok=(light>12**2)&(eig[...,0]>2.0**2)&(eig[...,0]>.025*eig[...,1])
    return disp,ok


def centered(v):
    w=v.astype(np.float64)-np.mean(v,dtype=np.float64)
    return w/max(np.linalg.norm(w),1.e-8)


def error(a,b):
    diff=centered(a)-centered(b)
    return diff@diff


def validate_prediction(grid,feat,pair,xy):
    # Only the green estimate supplies the correction. Both other channels are held out.
    a,b=pair
    gains=[]
    for k,c in ((1,0),(2,3)):
        source=feat[k,a,0]
        before=error(source,feat[k,b,0])
        corrected=error(source,filtered(grid[b][c],xy))
        wrong=error(source,filtered(grid[b][c],-xy))
        gains.append([round(float(1-corrected/max(before,1e-12)),5),
                      round(float(1-wrong/max(before,1e-12)),5)])
    return gains


A,B=np.array(PAIRS).T
def measure(grid,white,preset=None):
    f,all_planes=features(grid)
    vectors,good=fits(f[:,A],f[:,B])
    null,valid_null=fits(all_planes[:,1],all_planes[:,2])
    magnitudes=np.linalg.norm(vectors,axis=-1)
    green=magnitudes[0]
    idx=int(np.argmax(green)) if preset is None else NAMES.index(preset)
    raw_fraction=max(float(np.mean(data>=white-48)) for frame in grid for data,_,_ in frame)
    closure=np.linalg.norm(vectors-PROJ@vectors,axis=-1).max(axis=1)
    xy=vectors[:,idx]
    length=green[idx]
    direct_error=np.linalg.norm(xy[1:]-xy[0],axis=1)
    check=validate_prediction(grid,f,PAIRS[idx],xy[0]) if length<4 and good[:,idx].all() else []
    has_geometry=bool(good[:,idx].all() and raw_fraction<.01 and length<3.5)
    agree=bool(has_geometry and max(direct_error)<=.065+.08*length)
    green_closed=bool(good[0].all() and closure[0]<=.055+.02*length)
    prediction=bool(check and min(v[0] for v in check)>.05 and max(v[1] for v in check)<0)
    stable=bool(green_closed and good.all() and raw_fraction<.01 and
                np.max(closure)<=.075+.025*length and np.max(magnitudes)<3.5)
    return dict(pair=NAMES[idx],rgb_g_first=xy.round(5).tolist(),
                length=np.round(magnitudes[:,idx],5).tolist(),geometry=has_geometry,
                consistent=agree,green_closed=green_closed,six=stable,predicts=prediction,
                gains=check,closure=closure.round(5).tolist(),
                self_green=[round(float(z),5) for z in np.linalg.norm(null,axis=1)[valid_null]],
                max_per_color=np.round(magnitudes.max(axis=1),5).tolist(),
                vectors=vectors.round(5).tolist() if preset is None else None)



def verify(a,x,y,digest,extra=False):
    assert a.dtype==np.uint16 and a.shape[-1]==4
    assert hashlib.sha256(a.tobytes()).hexdigest()==digest
    grid=[]
    for dy,dx in (((1,1),(0,1),(0,0),(1,0)) if extra else DYX):
        frame=[]
        for k,(cy,cx) in enumerate(CFA):
            sy,sx=(cy-y-dy)%2,(cx-x-dx)%2
            frame.append((a[sy::2,sx::2,k].astype('f'),sy,sx))
        grid.append(frame)
    r=measure(grid,16383)
    assert r['six'] and r['consistent'] and len(r['self_green'])==4
    assert max(r['self_green']+r['max_per_color'])<=.10001
    return r

def main():
    count=0
    for file in sorted((ROOT/'extra').glob('*.json')):
        with np.load(file.with_suffix('.npz')) as z:
            for k,e in json.loads(file.read_text()).items():
                verify(z[k],*e['box'][:2],e['sha256'],True)
                count+=1
    print('Extra',count,flush=True)
    with open(ROOT/'index.csv') as f:
        rows=list(csv.DictReader(f))
    assert len({r['sha256_pixels'] for r in rows})==len(rows)
    for filename,group in groupby(rows,lambda r:r['file']):
        with np.load(ROOT/filename) as z:
            for r in group:
                a=z[r['key']]
                assert a.shape==(int(r['height']),int(r['width']),4)
                assert filename.startswith('test/')==(int(r['scene']) in (5,10,13,49,98))
                m=verify(a,int(r['x']),int(r['y']),r['sha256_pixels'])
                assert np.allclose(m['max_per_color'],[float(r[c+'_max']) for c in 'GRB'],atol=.00002)
                count+=1
    print('Verified',count)
if __name__=='__main__':
    main()

import os
# Ground classification of the map + 0.25 m ground height grid + rough road/sidewalk/grass split from camera colors.
import sys, numpy as np
from scipy import ndimage as ndi
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
C=0.25
pts=np.load(TMP+'/map_odom.npy')
tr=np.load(OUT+'/traj.npz'); cam_xy=tr['T_map_cam'][:,:2,3]
lo=np.floor(pts[:,:2].min(0)/C)*C; ij=np.floor((pts[:,:2]-lo)/C).astype(int); nx,ny=ij.max(0)+1
flat=ij[:,0]*ny+ij[:,1]
# lowest point per cell (2nd percentile is overkill at this density; min after dropping isolated stray points)
zmin=np.full(nx*ny,np.inf,np.float32); np.minimum.at(zmin,flat,pts[:,2]); zmin=zmin.reshape(nx,ny)
cnt=np.bincount(flat,minlength=nx*ny).reshape(nx,ny)
has=np.isfinite(zmin)
# ground surface: grow from the cells under the walked path (camera ~1.26 m above the ground) to neighbouring cells
# whose lowest point is within 0.25 m (curbs pass, walls / car bodies / roofs don't); stray below-ground points can't
# join because they jump both ways
from collections import deque
tr_=np.load(OUT+'/traj.npz')['T_map_cam'][:,:3,3]
pij=np.floor((tr_[:,:2]-lo)/C).astype(int)
seed=np.zeros((nx,ny),bool); dq=deque()
for (i,j),cz in zip(pij,tr_[:,2]):
    if 0<=i<nx and 0<=j<ny and has[i,j] and abs(zmin[i,j]-(cz-1.26))<0.5 and not seed[i,j]:
        seed[i,j]=True; dq.append((i,j))
print('path seed cells',len(dq))
while dq:
    i,j=dq.popleft(); z0=zmin[i,j]
    for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
        a2,b2=i+di,j+dj
        if 0<=a2<nx and 0<=b2<ny and not seed[a2,b2] and has[a2,b2] and abs(zmin[a2,b2]-z0)<0.25:
            seed[a2,b2]=True; dq.append((a2,b2))
# fill the ground grid: seeds' height, holes filled from the nearest seed, then lightly smoothed
gz=np.where(seed,zmin,np.nan)
idx=ndi.distance_transform_edt(~seed,return_distances=False,return_indices=True)
filled=gz[idx[0],idx[1]]
smooth=ndi.uniform_filter(filled,size=3)
# coverage: cells within 25 m of the camera path that have map points nearby
path_mask=np.zeros((nx,ny),bool); pij=np.floor((cam_xy-lo)/C).astype(int); path_mask[pij[:,0].clip(0,nx-1),pij[:,1].clip(0,ny-1)]=True
dpath=ndi.distance_transform_edt(~path_mask)*C
covered=(dpath<25)&(ndi.distance_transform_edt(~seed)*C<3)
height=np.where(covered,smooth,np.nan).astype(np.float32)
# per point: ground if within 0.15 m of the ground height under it
gp=smooth[ij[:,0],ij[:,1]]
is_ground=(pts[:,2]-gp<0.15)&(pts[:,2]-gp>-0.5)
print('ground points %d of %d (%.1f%%), grid %dx%d, covered cells %d'%(is_ground.sum(),len(pts),100*is_ground.mean(),nx,ny,covered.sum()))
# semantic split from colored voxels (rough)
cv=np.load(OUT+'/colored_voxels.npz'); cx=cv['xyz']; rgb=cv['rgb'].astype(np.float32)
cij=np.floor((cx[:,:2]-lo)/C).astype(int); ok=(cij>=0).all(1)&(cij[:,0]<nx)&(cij[:,1]<ny); cx=cx[ok]; rgb=rgb[ok]; cij=cij[ok]
g=smooth[cij[:,0],cij[:,1]]; on=np.abs(cx[:,2]-g)<0.15
cf=cij[on,0]*ny+cij[on,1]; n=np.bincount(cf,minlength=nx*ny)
mean=np.stack([np.bincount(cf,rgb[on,k],minlength=nx*ny) for k in range(3)],1)/np.maximum(n,1)[:,None]
mean=mean.reshape(nx,ny,3); n=n.reshape(nx,ny)
r_,g_,b_=mean[...,0],mean[...,1],mean[...,2]; bright=mean.mean(-1)
grass=(g_>r_*1.08)&(g_>b_*1.05)&(n>0)
# road vs sidewalk: brightness split (asphalt dark, concrete light) + walked-on cells count as sidewalk; + curb: road
# sits below the walked surface nearby
cands=(n>0)&~grass&covered
thr=np.median(bright[cands])
walk_h=np.where(path_mask, smooth, np.nan)
# local walked-surface height within 6 m, via nearest walked cell
widx=ndi.distance_transform_edt(~path_mask,return_distances=False,return_indices=True)
near_walk=smooth[widx[0],widx[1]]
lower=smooth<near_walk-0.08
road=cands&((bright<thr)|lower)&~(dpath<0.75)
sidewalk=cands&~road
labels=np.zeros((nx,ny),np.uint8); labels[sidewalk]=2; labels[road]=1; labels[grass&covered]=3
labels=ndi.median_filter(labels,size=3); labels[~covered]=0
print('labels: road %d sidewalk %d grass %d cells'%((labels==1).sum(),(labels==2).sum(),(labels==3).sum()))
np.savez_compressed(OUT+'/ground.npz',is_ground=np.packbits(is_ground),n_points=len(pts),cell=np.float32(C),origin_xy=lo.astype(np.float32),
    height=height,labels=labels,label_names=np.array(['unknown','road','sidewalk','grass']),frame='odom',
    note='is_ground is np.packbits over map_points order (np.unpackbits(...)[:n_points]); height[i,j] is the ground z at origin_xy+(i+0.5,j+0.5)*cell, NaN outside the walk; labels rough (color+curb heuristic)')

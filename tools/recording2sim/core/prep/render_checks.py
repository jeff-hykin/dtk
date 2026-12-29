# overview.png (top-down colored voxels + camera path) and proj_check_{1,2}.png (map points projected on keyframes)
import os, sys, json, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..','recording2sim_verify','scripts'))
from colorize import project
from labels import put_label
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
which=[int(a) for a in sys.argv[2:4]] if len(sys.argv)>3 else None
cam=json.load(open(OUT+'/camera.json')); W,H=cam['width'],cam['height']
tr=np.load(OUT+'/traj.npz')
import os
if os.path.exists(OUT+'/colored_voxels.npz') and os.environ.get('NO_OVERVIEW') is None:
    cv=np.load(OUT+'/colored_voxels.npz'); xyz=cv['xyz']; rgb=cv['rgb']
    px=0.1; lo=xyz[:,:2].min(0)-2; hi=xyz[:,:2].max(0)+2; sz=np.ceil((hi-lo)/px).astype(int)
    o=np.argsort(xyz[:,2]); ij=((xyz[o,:2]-lo)/px).astype(int)
    img=np.full((sz[1],sz[0],3),255,np.uint8); img[sz[1]-1-ij[:,1],ij[:,0]]=rgb[o][:,::-1]
    p=((tr['T_map_cam'][:,:2,3]-lo)/px).astype(int); p[:,1]=sz[1]-1-p[:,1]
    cv2.polylines(img,[p.reshape(-1,1,2)],False,(0,0,255),3)
    cv2.circle(img,tuple(p[0]),12,(0,200,0),-1)
    img=put_label(img,'colored voxels (top-down, odom frame, x right / y up, 0.1 m px) + camera path (red, start green)',(20,18),size=42)
    cv2.imwrite(OUT+'/overview.png',img)
    print('overview',img.shape)
pts=np.load(TMP+'/map_odom.npy')
# drop isolated points (fewer than 4 in their 0.16 m cell) so stray voxels don't paint over the check
kk=np.floor(pts/0.16).astype(np.int64); key=(kk[:,0]+20000)*1600000000+(kk[:,1]+20000)*40000+(kk[:,2]+20000)
_,inv,cn=np.unique(key,return_inverse=True,return_counts=True); pts=pts[cn[inv]>=4]
kf=json.load(open(OUT+'/keyframes.json'))['keyframes']
picks=which or [len(kf)//3, 2*len(kf)//3]
def nonground(q):
    """True for points more than 0.2 m above the lowest point in their 1 m cell"""
    gk=np.floor(q[:,:2]).astype(np.int64); gkey=(gk[:,0]+100000)*200000+gk[:,1]; ug,gi=np.unique(gkey,return_inverse=True)
    zmin=np.full(len(ug),np.inf); np.minimum.at(zmin,gi,q[:,2]); return q[:,2]>zmin[gi]+0.2
def project_check(img,T,q):
    Ti=np.linalg.inv(T); pc=q@Ti[:3,:3].T+Ti[:3,3]; ng=nonground(q)
    m=(pc[:,2]>0.3)&(pc[:,2]<30); pc=pc[m]; ng=ng[m]
    u,v=project(pc); m=(u>=0)&(u<W)&(v>=0)&(v<H); u,v,z,ng=u[m],v[m],pc[m,2],ng[m]
    zi=(v.astype(int)//2)*(W//2)+(u.astype(int)//2); zb=np.full((H//2)*(W//2),np.inf); np.minimum.at(zb,zi,z)
    m=(z<=zb[zi]*1.02+0.05)&ng; u,v,z=u[m],v[m],z[m]
    col=cv2.applyColorMap((np.clip(np.log(z/0.3)/np.log(60),0,1)*255).astype(np.uint8).reshape(-1,1),cv2.COLORMAP_TURBO).reshape(-1,3)
    over=(img*0.6).astype(np.uint8); over[v.astype(int),u.astype(int)]=col
    return np.concatenate([img,over],1), len(u)
if __name__=='__main__':
  for n,k in enumerate(picks,1):
    T=np.array(kf[k]['T_map_cam']); img=cv2.imread(OUT+'/'+kf[k]['file'])
    q=pts[np.abs(pts[:,:2]-T[:2,3]).max(1)<40]
    out,npts=project_check(img,T,q)
    out=put_label(out,'keyframe %s | left: image | right: non-ground map points projected (color = depth)'%kf[k]['file'],(10,8),size=24)
    cv2.imwrite(OUT+'/proj_check_%d.png'%n,out)
    print('proj', n, k, kf[k]['file'], npts)

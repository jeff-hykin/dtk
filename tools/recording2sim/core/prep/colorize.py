import os
# Camera colors on the final map: every 3rd posed color frame, points 0.3-6 m, depth-buffered (1/4-res z-buffer),
# each point's color the average over the frames that saw it. Same recipe as Map Editor's generate-colors.
import json, numpy as np, cv2
OUT=os.environ['SIM_BUILD']
EVERY=3; RMIN=0.3; RMAX=6.0; ZB=4
cam=json.load(open(OUT+'/camera.json')); K=np.array(cam['K']); D=np.array(cam['D']); W,H=cam['width'],cam['height']
# The lens polynomial folds points far outside the view back into the image, so only points within the view's
# undistorted bounds (the image border undistorted, 5% slack) are projected.
_edge=np.array([[u,v] for u in np.linspace(0,W,9) for v in (0,H)]+[[u,v] for u in (0,W) for v in np.linspace(0,H,9)],np.float64)
_und=cv2.undistortPoints(_edge.reshape(-1,1,2),K,D).reshape(-1,2)
XMAX,YMAX=np.abs(_und[:,0]).max()*1.05,np.abs(_und[:,1]).max()*1.05
# camera_check.py's correction of the camera's mount (verify/camera_correction.json), when there is one
_corr=os.path.join(OUT,'verify','camera_correction.json')
CORR=np.array(json.load(open(_corr))['T_cam_corrected']) if os.path.exists(_corr) else np.eye(4)
def project(pc):
    x=pc[:,0]/pc[:,2]; y=pc[:,1]/pc[:,2]; r2=x*x+y*y
    k1,k2,p1,p2,k3,k4,k5,k6=D[:8]
    rad=(1+k1*r2+k2*r2**2+k3*r2**3)/(1+k4*r2+k5*r2**2+k6*r2**3)
    xd=x*rad+2*p1*x*y+p2*(r2+2*x*x); yd=y*rad+p1*(r2+2*y*y)+2*p2*x*y
    return K[0,0]*xd+K[0,2], K[1,1]*yd+K[1,2]
def init(pts_, keys_, starts_, ends_):
    global pts, cellkeys, starts, ends
    pts=pts_; cellkeys=keys_; starts=starts_; ends=ends_
CELL=4.0
def near(c):
    lo=np.floor((c-RMAX)/CELL).astype(int); hi=np.floor((c+RMAX)/CELL).astype(int)
    out=[]
    for i in range(lo[0],hi[0]+1):
        for j in range(lo[1],hi[1]+1):
            k=(i+100000)*200000+(j+100000)
            a=np.searchsorted(cellkeys,k)
            if a<len(cellkeys) and cellkeys[a]==k: out.append(np.arange(starts[a],ends[a]))
    return np.concatenate(out) if out else np.zeros(0,int)
def color_frame(img,T):
    """(point indices, rgb float32) this frame colors, with a depth buffer: a point behind a nearer surface takes nothing."""
    T=T@CORR
    cand=near(T[:3,3])
    if len(cand)==0: return cand,np.zeros((0,3),np.float32)
    Tinv=np.linalg.inv(T); pc=pts[cand]@Tinv[:3,:3].T.astype(np.float32)+Tinv[:3,3].astype(np.float32)
    dist=np.linalg.norm(pc,axis=1); m=(pc[:,2]>0.1)&(dist>=RMIN)&(dist<=RMAX)
    m&=(np.abs(pc[:,0])<XMAX*pc[:,2])&(np.abs(pc[:,1])<YMAX*pc[:,2])
    cand=cand[m]; pc=pc[m]
    u,v=project(pc); m=(u>=0)&(u<W-0.5)&(v>=0)&(v<H-0.5)
    cand=cand[m]; u=u[m]; v=v[m]; z=pc[m,2]
    zi=(v.astype(int)//ZB)*(W//ZB)+(u.astype(int)//ZB)
    zb=np.full((H//ZB)*(W//ZB),np.inf,np.float32); np.minimum.at(zb,zi,z)
    vis=z<=zb[zi]*1.03+0.08
    c=img[np.round(v[vis]).astype(int).clip(0,H-1),np.round(u[vis]).astype(int).clip(0,W-1)]
    return cand[vis],c[:,::-1].astype(np.float32)

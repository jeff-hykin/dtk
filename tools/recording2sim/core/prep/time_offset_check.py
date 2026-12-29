# Edge-alignment score of projected non-ground map points vs image edges, for camera time offsets (pose at ts+dt)
import sys, json, numpy as np, cv2
from scipy.spatial.transform import Rotation as R, Slerp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import os; os.environ['NO_OVERVIEW']='1'
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
from colorize import project
cam=json.load(open(OUT+'/camera.json')); W,H=cam['width'],cam['height']
d=np.load(TMP+'/pass1.npz'); od=d['odom']; od=od[np.argsort(od[:,0])]; _,u=np.unique(od[:,0],return_index=True); od=od[u]
sl=Slerp(od[:,0],R.from_quat(od[:,5:9])); Tmc=np.load(OUT+'/traj.npz')['T_mid360_cam']
def pose(t):
    T=np.eye(4); T[:3,:3]=sl([t]).as_matrix()[0]; T[:3,3]=[np.interp(t,od[:,0],od[:,c]) for c in (2,3,4)]; return T@Tmc
pts=np.load(TMP+'/map_odom.npy')
kf=json.load(open(OUT+'/keyframes.json'))['keyframes']
frames=[int(a) for a in sys.argv[2:]]
offs=np.round(np.arange(float(os.environ.get("O0",-0.15)),float(os.environ.get("O1",0.151)),0.025),3); tot=np.zeros(len(offs))
for k in frames:
    img=cv2.imread(OUT+'/'+kf[k]['file'],0); e=cv2.Canny(cv2.GaussianBlur(img,(5,5),0),40,120)
    dt_=cv2.distanceTransform((e==0).astype(np.uint8),cv2.DIST_L2,3)
    t=kf[k]['ts']; T0=pose(t); q=pts[np.abs(pts[:,:2]-T0[:2,3]).max(1)<25]
    gk=np.floor(q[:,:2]).astype(np.int64); gkey=(gk[:,0]+100000)*200000+gk[:,1]; ug,gi=np.unique(gkey,return_inverse=True)
    zmin=np.full(len(ug),np.inf); np.minimum.at(zmin,gi,q[:,2]); q=q[q[:,2]>zmin[gi]+0.3]
    row=[]
    for o in offs:
        T=pose(t+o); Ti=np.linalg.inv(T); pc=q@Ti[:3,:3].T+Ti[:3,3]; pc=pc[(pc[:,2]>0.5)&(pc[:,2]<20)]
        uu,vv=project(pc); m=(uu>=0)&(uu<W)&(vv>=0)&(vv<H)
        row.append(np.mean(np.minimum(dt_[vv[m].astype(int),uu[m].astype(int)],30)))
    row=np.array(row); tot+=row/row.min(); print(k, ' '.join('%+.3f:%.2f'%(o,r) for o,r in zip(offs,row)))
print('sum (normalized):', ' '.join('%+.3f:%.3f'%(o,r) for o,r in zip(offs,tot/len(frames))))

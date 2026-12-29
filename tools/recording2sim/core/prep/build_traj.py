# traj.npz + keyframes/ + keyframes.json + camera.json from pass1 (corrected odom->mid360_link) and /tf_static.
import sys, json, os, numpy as np, cv2
from scipy.spatial.transform import Rotation as R, Slerp
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
P=os.environ['RECORDING']
r=make_reader(open(P,'rb'),decoder_factories=[DecoderFactory()])
static={}; info=None
for sch,ch,msg,dec in r.iter_decoded_messages(topics=['/tf_static','/orbbec/color_image/camera_info']):
    if ch.topic=='/tf_static':
        for t in dec.transforms:
            tr=t.transform; M=np.eye(4); M[:3,:3]=R.from_quat([tr.rotation.x,tr.rotation.y,tr.rotation.z,tr.rotation.w]).as_matrix()
            M[:3,3]=[tr.translation.x,tr.translation.y,tr.translation.z]; static[t.child_frame_id]=(t.header.frame_id,M)
    else: info=dec
    if static and info is not None: break
# chain mid360_link -> orbbec_color_optical_frame, walked up from the camera_info's frame
frame=info.header.frame_id; chain=[]; M=np.eye(4)
while frame!='mid360_link':
    parent,T=static[frame]; chain.append(f'{parent}->{frame}'); M=T@M; frame=parent
chain=chain[::-1]; T_mid_cam=M
print('chain:', ' , '.join(chain)); print('T_mid360_cam=\n',T_mid_cam.round(4))
d=np.load(TMP+'/pass1.npz'); odom=d['odom']; odom=odom[np.argsort(odom[:,0])]
_,u=np.unique(odom[:,0],return_index=True); odom=odom[u]
ts=d['img_ts']; order=np.argsort(ts)
print('img header-log offset: median %.4f s, odom header-log median %.4f s'%(np.median(d['img_log']-ts),np.median(odom[:,1]-odom[:,0])))
ot=odom[:,0]; gaps=np.diff(ot); print('odom: n=%d, dt median %.3f, gaps>0.3s: %d (max %.2f s)'%(len(ot),np.median(gaps),(gaps>0.3).sum(),gaps.max()))
sl=Slerp(ot,R.from_quat(odom[:,5:9]))
inside=(ts>=ot[0])&(ts<=ot[-1])
i=np.clip(np.searchsorted(ot,ts),1,len(ot)-1)
bracket=ot[i]-ot[i-1]; ok=inside&(bracket<0.3)
tq=ts[ok]; Rm=sl(tq).as_matrix()
w=((tq-ot[i[ok]-1])/bracket[ok])[:,None]; tpos=odom[i[ok]-1,2:5]*(1-w)+odom[i[ok],2:5]*w
T=np.tile(np.eye(4),(len(tq),1,1)); T[:,:3,:3]=Rm; T[:,:3,3]=tpos
Tcam=T@T_mid_cam
idx=np.nonzero(ok)[0]; o=np.argsort(tq); idx=idx[o]; tq=tq[o]; Tcam=Tcam[o]
print('color frames %d, posed %d (%d outside odom span / in gaps)'%(len(ts),len(idx),len(ts)-len(idx)))
np.savez(OUT+'/traj.npz', ts=tq, T_map_cam=Tcam.astype(np.float64), frame_index=idx, T_mid360_cam=T_mid_cam,
         map_frame='odom', camera_frame=info.header.frame_id)
# camera.json
cam=dict(width=int(info.width),height=int(info.height),frame_id=info.header.frame_id,distortion_model=info.distortion_model,
         D=list(map(float,info.d)),K=np.array(info.k).reshape(3,3).tolist(),P=np.array(info.p).reshape(3,4).tolist(),
         rectified=False, note='P==K and D nonzero: images are the raw (unrectified) color stream; apply D (OpenCV rational model: k1,k2,p1,p2,k3,k4,k5,k6) when projecting. Distortion is small (~1-2% at the corners).')
json.dump(cam,open(OUT+'/camera.json','w'),indent=1)
# keyframes: every 0.75 m of travel or 15 deg of turn since the last keyframe
keep=[0]
for k in range(1,len(tq)):
    A=Tcam[keep[-1]]; B=Tcam[k]
    dist=np.linalg.norm(B[:3,3]-A[:3,3]); ang=np.degrees(np.arccos(np.clip((np.trace(A[:3,:3].T@B[:3,:3])-1)/2,-1,1)))
    if dist>=0.75 or ang>=15: keep.append(k)
print('keyframes', len(keep))
np.save(TMP+'/keep.npy',np.array(keep))
kf=[dict(ts=float(tq[k]),file='keyframes/%.6f.jpg'%tq[k],T_map_cam=Tcam[k].round(6).tolist()) for k in keep]
json.dump(dict(map_frame='odom',camera_frame=info.header.frame_id,convention='T_map_cam maps camera-optical points (x right, y down, z forward) into the map frame (odom, +z up, m)',keyframes=kf),open(OUT+'/keyframes.json','w'))

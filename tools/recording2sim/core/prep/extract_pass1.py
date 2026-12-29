import os
# Pass 1: one read of the recording: every /tf edge odom->mid360_link (corrected), color image stamps, gps fixes.
# (No image bytes are kept: pass2_frames.py streams the frames it needs.)
import sys, struct, numpy as np, time
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
P=os.environ['RECORDING']
TMP=sys.argv[1]
r=make_reader(open(P,'rb'),decoder_factories=[DecoderFactory()])
odom=[]; other_dyn={}
img_ts=[]; img_log=[]; img_off=[]; img_len=[]; fmt=set()
pos=0
gps=[]
t0=time.time(); n=0
for sch,ch,msg,dec in r.iter_decoded_messages(topics=['/tf','/orbbec/color_image/compressed','/gps/fix']):
    n+=1
    if n%20000==0: print(n, msg.log_time/1e9-1797563727.6, f'{time.time()-t0:.0f}s', flush=True)
    if ch.topic=='/tf':
        for t in dec.transforms:
            k=(t.header.frame_id,t.child_frame_id)
            st=t.header.stamp.sec+t.header.stamp.nanosec*1e-9
            tr=t.transform; row=[st,msg.log_time/1e9,tr.translation.x,tr.translation.y,tr.translation.z,tr.rotation.x,tr.rotation.y,tr.rotation.z,tr.rotation.w]
            if k==('odom','mid360_link'): odom.append(row)
            else: other_dyn.setdefault(k,[]).append(row)
    elif ch.topic=='/gps/fix':
        gps.append([dec.header.stamp.sec+dec.header.stamp.nanosec*1e-9,dec.latitude,dec.longitude,dec.altitude,dec.status.status])
    else:
        fmt.add(dec.format)
        img_ts.append(dec.header.stamp.sec+dec.header.stamp.nanosec*1e-9); img_log.append(msg.log_time/1e9)
# check every non-odom edge is constant (static rebroadcast)
var={}
for k,rows in other_dyn.items():
    a=np.array(rows); var[str(k)]=float(np.abs(a[:,2:]-a[0,2:]).max())
print('non-odom /tf edges max deviation from first value:', {k:v for k,v in var.items() if v>1e-6} or 'all constant')
print('formats',fmt)
wo=np.array(other_dyn[('world','odom')][0][2:])
np.savez(TMP+'/pass1.npz', odom=np.array(odom), img_ts=np.array(img_ts), img_log=np.array(img_log), gps=np.array(gps), world_odom=wo)
print('done', len(odom), len(img_ts), f'{time.time()-t0:.0f}s')

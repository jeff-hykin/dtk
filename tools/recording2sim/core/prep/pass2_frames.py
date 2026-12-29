import os
# Pass 2: stream the color frames from the mcap once: keyframes -> JPEG; every 3rd posed frame -> camera colors on the
# final map (colorize.work_one), accumulated in per-worker shared memory. Nothing but keyframes is written to disk.
import sys, json, numpy as np, cv2, multiprocessing as mp, time
from multiprocessing import shared_memory
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import colorize as C
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
P=os.environ['RECORDING']
NW=12
def worker(q, n, acc_name, cnt_name, pts_name, keys, starts, ends):
    shp=[shared_memory.SharedMemory(name=x) for x in (acc_name,cnt_name,pts_name)]
    acc=np.ndarray((n,3),np.float32,buffer=shp[0].buf); cnt=np.ndarray(n,np.uint16,buffer=shp[1].buf)
    pts=np.ndarray((n,3),np.float32,buffer=shp[2].buf)
    C.init(pts,keys,starts,ends)
    while True:
        item=q.get()
        if item is None: break
        png,T=item
        img=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR)
        cand,c=C.color_frame(img,T)
        acc[cand]+=c; cnt[cand]+=1
    for s in shp: s.close()
if __name__=='__main__':
    mp.set_start_method('spawn')
    pts=np.load(TMP+'/map_odom.npy'); n=len(pts)
    ij=np.floor(pts[:,:2]/C.CELL).astype(np.int64); key=(ij[:,0]+100000)*200000+(ij[:,1]+100000)
    o=np.argsort(key,kind='stable'); key=key[o]
    ukeys,starts=np.unique(key,return_index=True); ends=np.r_[starts[1:],n]
    sp=shared_memory.SharedMemory(create=True,size=n*12); spts=np.ndarray((n,3),np.float32,buffer=sp.buf); spts[:]=pts[o]
    shms=[]; 
    for w in range(NW):
        a=shared_memory.SharedMemory(create=True,size=n*12); b=shared_memory.SharedMemory(create=True,size=n*2)
        np.ndarray(n*3,np.float32,buffer=a.buf)[:]=0; np.ndarray(n,np.uint16,buffer=b.buf)[:]=0; shms.append((a,b))
    qs=[mp.Queue(maxsize=8) for _ in range(NW)]
    procs=[mp.Process(target=worker,args=(qs[w],n,shms[w][0].name,shms[w][1].name,sp.name,ukeys,starts,ends)) for w in range(NW)]
    for p in procs: p.start()
    tr=np.load(OUT+'/traj.npz'); ts=tr['ts']; T=tr['T_map_cam']; keep=set(np.load(TMP+'/keep.npy').tolist())
    color_set=set(range(0,len(ts),C.EVERY))
    lookup={round(t,6):k for k,t in enumerate(ts)}
    r=make_reader(open(P,'rb'),decoder_factories=[DecoderFactory()])
    nk=nc=0; t0=time.time(); rr=0
    for s,ch,msg,dec in r.iter_decoded_messages(topics=['/orbbec/color_image/compressed']):
        st=round(dec.header.stamp.sec+dec.header.stamp.nanosec*1e-9,6); k=lookup.get(st)
        if k is None: continue
        if k in keep or k in color_set:
            png=bytes(dec.data)
            if k in keep:
                img=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR)
                cv2.imwrite(OUT+'/keyframes/%.6f.jpg'%ts[k],img,[cv2.IMWRITE_JPEG_QUALITY,92]); nk+=1
            if k in color_set:
                qs[rr%NW].put((png,T[k])); rr+=1; nc+=1
        if (nk+nc)%1000==0: print('keyframes %d, color frames %d, %.0fs'%(nk,nc,time.time()-t0),flush=True)
    for q in qs: q.put(None)
    for p in procs: p.join()
    acc=np.zeros((n,3),np.float64); cnt=np.zeros(n,np.int64)
    for a,b in shms:
        acc+=np.ndarray((n,3),np.float32,buffer=a.buf); cnt+=np.ndarray(n,np.uint16,buffer=b.buf); a.close(); a.unlink(); b.close(); b.unlink()
    seen=cnt>0; rgb=(acc[seen]/cnt[seen,None]).round().clip(0,255).astype(np.uint8)
    np.savez_compressed(OUT+'/colored_voxels.npz',xyz=spts[seen].copy(),rgb=rgb,n_frames=np.minimum(cnt[seen],65535).astype(np.uint16),voxel_size=np.float32(0.04),
        frame='odom',recipe=f'every {C.EVERY}th posed color frame ({nc} frames), {C.RMIN}-{C.RMAX} m, 1/{C.ZB}-res depth buffer, mean color')
    sp.close(); sp.unlink()
    print('done: keyframes %d, colored %d of %d points from %d frames, %.0fs'%(nk,seen.sum(),n,nc,time.time()-t0))

"""Landmarks from a calibrated reference camera, matched target pixels and LiDAR planes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from calibration.fit import project, rays, transformed
from calibration.recording import Decoder, image, make_reader, read_recording, resolve_tf, stamp


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording')
    p.add_argument('camera')
    p.add_argument('--reference-camera',required=True)
    p.add_argument('--reference-info',required=True)
    p.add_argument('--lidar',required=True)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--seconds',type=float,default=45)
    p.add_argument('--frames',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(argv)
    if args.camera.strip("/") == args.reference_camera.strip("/"):
        raise ValueError("Target and reference streams must be distinct")
    pairs, edges, info, ref, _ = read_recording(args.recording,args.reference_camera,args.lidar,
        start=args.start, seconds=args.seconds, frames=args.frames, motion_compensate=True,info_topic=args.reference_info)
    if info is None:
        raise ValueError('Reference camera requires recorded intrinsics')
    K=np.array(getattr(info,'k',getattr(info,'K',[]))).reshape(3,3)
    D=np.array(getattr(info,'d',getattr(info,'D',[])))
    model=info.distortion_model
    mount=resolve_tf(edges,pairs[0]['lidar_frame'],pairs[0]['camera_frame'])
    if (info.height,info.width)!=pairs[0]['image'].shape[:2] or info.header.frame_id!=pairs[0]['camera_frame']:
        raise ValueError('Reference CameraInfo frame or image dimensions mismatch')
    times=np.array([pair['ts'] for pair in pairs])
    matched={}
    decoder=Decoder()
    with open(args.recording,'rb') as stream:
        reader=make_reader(stream)
        begin=reader.get_summary().statistics.message_start_time
        for schema,ch,msg in reader.iter_messages(topics=[args.camera],start_time=begin+int(args.start*1e9),end_time=begin+int((args.start+args.seconds)*1e9)):
            obj=decoder.decode(schema,ch,msg)
            ts=stamp(obj,msg.log_time,'sensor')
            i=int(np.argmin(abs(times-ts)))
            dt=abs(times[i]-ts)
            if dt<=.01 and (i not in matched or dt<matched[i][0]):
                matched[i]=(dt,image(obj),obj.header.frame_id,ts)
    detector=cv2.SIFT_create(nfeatures=3500)
    matcher=cv2.BFMatcher()
    xyz_rows=[]; pixels=[]; timestamps=[]
    shape=None
    for i,(dt,target,frame,target_ts) in sorted(matched.items()):
        pair=pairs[i]
        if shape is not None and shape!=target.shape:raise ValueError('Target resolution changes')
        shape=target.shape
        a,da=detector.detectAndCompute(pair['image'],None)
        b,db=detector.detectAndCompute(target,None)
        if da is None or db is None or min(len(da),len(db))<2:continue
        reverse={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(db,da,k=2) if m.distance<.72*n.distance}
        matches=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.72*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
        if not matches:continue
        uv=np.array([a[m.queryIdx].pt for m in matches])
        target_uv=np.array([b[m.trainIdx].pt for m in matches])
        xyz=transformed(pair['points'],mount)
        xyz=xyz[xyz[:,2]>.3]
        if len(xyz)<8:continue
        dist,idx=cKDTree(project(xyz,K,D,model)).query(uv,k=8)
        patches=xyz[idx];centers=patches.mean(1)
        _,sv,vt=np.linalg.svd(patches-centers[:,None],full_matrices=False)
        normal=vt[:,-1];unit,valid=rays(uv,K,D,model,return_valid=True)
        cosine=(normal*unit).sum(1)
        depth=(normal*centers).sum(1)/np.where(abs(cosine)>.01,cosine,np.nan)
        keep=valid&(dist[:,-1]<25)&(sv[:,1]>.015)&(sv[:,2]<.12*sv[:,1])&(sv[:,0]<1)&(abs(cosine)>.3)&(depth>.5)&(depth<30)
        hits=unit[keep]*depth[keep,None]
        xyz_rows.extend(transformed(hits,np.linalg.inv(mount)).tolist())
        pixels.extend(target_uv[keep].tolist())
        timestamps.extend([float(target_ts)]*len(hits))
    if len(xyz_rows)<12:raise ValueError(f'Only {len(xyz_rows)} reference-eye landmarks')
    with args.out.open('x') as file:
        json.dump(dict(camera=args.camera,point_frame=pairs[0]['lidar_frame'],width=shape[1],height=shape[0],
            xyz_m=xyz_rows,uv_px=pixels,timestamps=timestamps,reference_camera=ref),file)
    return 0

"""Experimental lens refinement from feature tracks and recorded camera motion.

Known relative poses give spherical epipolar constraints, independent of neural
range predictions. Localization/mounting errors and moving objects remain risks;
this module never certifies a calibration.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from calibration.fit import Geometry, rays, inverse_domain_excess
from calibration.recording import resolve_tf, resolve_tf_at, Decoder, kind, stamp, tf_matrix, interpolate_pose, image
from mcap.reader import make_reader


def skew(t):
    x,y,z=t
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def ray_gradient_squared(uv, unit, normal, K, D):
    """Squared pixel gradient of dot(normal, ray(uv)) on the central branch."""
    focal = np.array([K[0, 0], K[1, 1]])
    xy = (uv-K[:2, 2])/focal
    rd = np.linalg.norm(xy, axis=1)
    direction = xy/np.maximum(rd, 1e-12)[:, None]
    sine = np.linalg.norm(unit[:, :2], axis=1)
    u = np.arctan2(sine, unit[:, 2])**2
    slope = 1+u*(3*D[0]+u*(5*D[1]+u*(7*D[2]+9*u*D[3])))
    radial = (normal[:, :2]*direction).sum(1)
    tangent = normal[:, :2]-radial[:, None]*direction
    # The radial derivative follows the inverse lens polynomial. The
    # transverse derivative rotates the ray about the optical axis.
    along = (radial*unit[:, 2]-sine*normal[:, 2])/np.maximum(slope, 1e-10)
    across = sine/np.maximum(rd, 1e-12)
    gradient = (direction*along[:, None] + tangent*across[:, None])/focal
    center = rd < 1e-10
    gradient[center] = normal[center, :2]/focal
    return (gradient**2).sum(1)


def epipolar_errors(first, second, relative, K, D):
    """Spherical epipolar residual with analytic pixel-space Sampson normalization."""
    length = np.linalg.norm(relative[:3, 3])
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("Epipolar alignment needs nonzero camera translation")
    a = rays(first, K, D, 'equidistant')
    b = rays(second, K, D, 'equidistant')
    E = skew(relative[:3, 3]/length) @ relative[:3, :3]
    normal_b = a @ E.T
    normal_a = b @ E
    signed = np.sum(b*normal_b, axis=1)
    norm2 = (ray_gradient_squared(first, a, normal_a, K, D)
             + ray_gradient_squared(second, b, normal_b, K, D))
    return np.sqrt(2)*signed/np.maximum(np.sqrt(norm2), 1e-12)


def read_motion_frames(path,camera,*,start=0,seconds=60,frames=48):
    """Decode images without requiring map localization or a point-cloud stream."""
    decoder=Decoder();pairs=[];edges={};video=None;started=False;metadata={}
    with open(path,'rb') as file:
        reader=make_reader(file);summary=reader.get_summary()
        if summary is None or summary.statistics is None:raise ValueError('MCAP needs a summary/index')
        matches=[c.topic for c in summary.channels.values() if c.topic.lstrip('/')==camera.lstrip('/')]
        matches=list(set(matches))
        if len(matches)!=1:raise ValueError('Camera stream is missing or ambiguous')
        camera=matches[0]
        topics=[camera]+[c.topic for c in summary.channels.values() if kind(summary.schemas.get(c.schema_id),c)=='TFMessage']
        begin=summary.statistics.message_start_time+int(start*1e9)
        end=min(begin+int(seconds*1e9),summary.statistics.message_end_time+1)
        if frames<1 or end<=begin:raise ValueError('Invalid frame count or time window')
        step=(end-begin)/frames;next_frame=begin
        for schema,channel,message in reader.iter_messages(topics=topics,end_time=end):
            obj=decoder.decode(schema,channel,message);k=kind(schema,channel)
            if k=='TFMessage':
                for t in obj.transforms:
                    key=(t.header.frame_id,t.child_frame_id);matrix=tf_matrix(t)
                    values=edges.setdefault(key,[])
                    if not values or (len(values)==1 and not np.allclose(values[0],matrix,atol=1e-6)):values.append(matrix)
                continue
            if k=='CompressedVideo':
                import av
                from fractions import Fraction
                if video is None:video=av.CodecContext.create({'h265':'hevc'}.get(obj.format,obj.format),'r')
                packet=av.Packet(bytes(obj.data));packet.pts=packet.dts=message.log_time;packet.time_base=Fraction(1,10**9)
                metadata[message.log_time]=(stamp(obj,message.log_time,'sensor'),obj.frame_id)
                try:decoded=video.decode(packet)
                except av.error.InvalidDataError:
                    if started:raise
                    metadata.pop(message.log_time,None);continue
                for frame in decoded:
                    started=True;logged=frame.pts
                    if logged not in metadata:raise ValueError('Video decoder did not preserve timestamps')
                    ts,frame_id=metadata.pop(logged)
                    if logged>=next_frame:
                        pairs.append(dict(ts=ts,image=frame.to_ndarray(format='bgr24'),camera_frame=frame_id))
                        next_frame=logged+step
            elif k in ('Image','CompressedImage'):
                if message.log_time>=next_frame:
                    pairs.append(dict(ts=stamp(obj,message.log_time,'sensor'),image=image(obj),camera_frame=obj.header.frame_id))
                    next_frame=message.log_time+step
            else:raise ValueError('Expected an image or compressed video camera stream')
    if len(pairs)<6:raise ValueError('Need at least six decoded frames')
    if len({(p['image'].shape,p['camera_frame']) for p in pairs})!=1:raise ValueError('Camera resolution or frame changes')
    return pairs,edges


def attach_motion_reference(pairs,path,edges=None,reference='map'):
    """Use continuous odometry for relative motion, excluding global map-localization corrections."""
    decoder=Decoder();history={}
    if edges is None:edges={}
    first=min(p['ts'] for p in pairs)-1;last=max(p['ts'] for p in pairs)+1
    with open(path,'rb') as file:
        reader=make_reader(file);summary=reader.get_summary()
        topics=[c.topic for c in summary.channels.values() if kind(summary.schemas.get(c.schema_id),c)=='TFMessage']
        for schema,channel,message in reader.iter_messages(topics=topics):
            for t in decoder.decode(schema,channel,message).transforms:
                ts=stamp(t,message.log_time,'sensor');matrix=tf_matrix(t)
                key=(t.header.frame_id,t.child_frame_id)
                values=edges.setdefault(key,[])
                if not values or (len(values)==1 and not np.allclose(values[0],matrix,atol=1e-6)):
                    values.append(matrix)
                if first<=ts<=last:
                    history.setdefault(key,[]).append((ts,matrix))
    for pair in pairs:
        pair['T_body_reference']=resolve_tf_at(edges,history,reference,'base_link',pair['ts'])
    return sorted(dict(history.get((reference,'base_link'),[])).items())


def collect_tracks(pairs, mounting, *, span=1):
    detector=cv2.SIFT_create(nfeatures=3500)
    features=[]
    for pair in pairs:
        kp,desc=detector.detectAndCompute(cv2.cvtColor(pair['image'],cv2.COLOR_BGR2GRAY),None)
        features.append((np.array([k.pt for k in kp]),desc))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    tracks=[]
    for i in range(len(pairs)-1):
        for j in range(i+1,min(i+1+span,len(pairs))):
            A=mounting @ np.array(pairs[i]['T_body_reference'])
            B=mounting @ np.array(pairs[j]['T_body_reference'])
            relative=B @ np.linalg.inv(A)
            baseline=np.linalg.norm(relative[:3,3])
            if baseline < (.15 if span == 1 else .075):
                continue
            first,da=features[i];second,db=features[j]
            if da is None or db is None or min(len(da),len(db))<2:
                continue
            forward=matcher.knnMatch(da,db,k=2);backward=matcher.knnMatch(db,da,k=2)
            reverse={m.queryIdx:m.trainIdx for m,n in backward if m.distance < .7*n.distance}
            matches=[m for m,n in forward if m.distance < .7*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
            if len(matches)<30:
                continue
            tracks.append(dict(first=first[[m.queryIdx for m in matches]],
                               second=second[[m.trainIdx for m in matches]],relative=relative,
                               frame=i,next_frame=j,timestamps=[pairs[i]['ts'],pairs[j]['ts']],baseline=float(baseline)))
    return tracks


def fit_tracks(tracks, K, D, size, max_nfev=200, pose_history=None, mounting=None):
    if len(tracks)<6:
        raise ValueError('Need at least six sufficiently translated frame pairs with mutual feature matches')
    # Disjoint images: each fourth pair is test; omit its neighbors from training.
    held_ids=set(range(3,len(tracks),4))
    held=[tracks[i] for i in held_ids]
    held_frames={t[k] for t in held for k in ['frame','next_frame']}
    train=[t for i,t in enumerate(tracks) if i not in held_ids and not held_frames.intersection([t['frame'],t['next_frame']])]
    if len(train)<3 or not held:
        raise ValueError('Insufficient disjoint training/test image pairs')
    h,w=size
    reference=K.copy()
    reference[0,0]=reference[1,1]=w/np.deg2rad(156)
    reference[:2,2]=[(w-1)/2,(h-1)/2]
    geometry=Geometry(reference,D,np.eye(4),size)
    # All focal initializations search the same physical domain. Seed-relative
    # bounds would prevent a valid multi-start comparison when domains differ.
    low=np.array([np.log(156/210),np.log(156/210),-.1,-.1,-.3,-.06])
    high=np.array([np.log(156/90),np.log(156/90),.1,.1,.3,.06])
    geometry.bounds=np.maximum(abs(low),abs(high))
    if pose_history is not None:
        if mounting is None:raise ValueError('Clock fitting requires camera mounting')
        low=np.r_[low,-.5];high=np.r_[high,.5]
        # Work in relative time: finite-difference steps disappear when added
        # directly to Unix-epoch floats (~1e9 seconds).
        time_origin=pose_history[0][0]
        relative_history=[(ts-time_origin,pose) for ts,pose in pose_history]
    def relative_at(t,x):
        if pose_history is None:return t['relative']
        a,b=t['timestamps'];offset=x[6]
        A=interpolate_pose(relative_history,a-time_origin+offset);B=interpolate_pose(relative_history,b-time_origin+offset)
        return mounting @ np.linalg.inv(B) @ A @ np.linalg.inv(mounting)
    def residual(x,items,penalties=False):
        k,d,_=geometry.unpack(x)
        values=[epipolar_errors(t['first'],t['second'],relative_at(t,x),k,d) for t in items]
        if penalties:
            values.extend(10*inverse_domain_excess(t[key],k,d) for t in items for key in ['first','second'])
        return np.concatenate(values)
    initial=np.array([np.log(K[0,0]/reference[0,0]),np.log(K[1,1]/reference[1,1]),
                      (K[0,2]-reference[0,2])/w,(K[1,2]-reference[1,2])/h,0,0])
    if pose_history is not None:initial=np.r_[initial,0.]
    result=least_squares(lambda x:residual(x,train,penalties=True),initial,bounds=(low,high),
                         loss='soft_l1',f_scale=2.,x_scale='jac',max_nfev=max_nfev,
                         ftol=1e-9,xtol=1e-9,gtol=1e-9)
    k,d,_=geometry.unpack(result.x)
    def metrics(x,items):
        error=abs(residual(x,items))
        k,d,_=geometry.unpack(x)
        valid=np.concatenate([rays(t[key],k,d,'equidistant',return_valid=True)[1] for t in items for key in ['first','second']])
        return dict(points=len(error),inverse_support_fraction=float(valid.mean()),median_sampson_px=float(np.median(error)),
                    p90_sampson_px=float(np.percentile(error,90)),fraction_within_3px=float(np.mean(error<3)))
    singular=np.linalg.svd(result.jac*np.maximum(abs(low),abs(high)),compute_uv=False)
    report=dict(status='unvalidated',accepted=False,clock_offset_seconds=float(result.x[6]) if pose_history is not None else 0.,optimizer_success=bool(result.success),
                evaluations=result.nfev,bound_reached=bool(np.any((result.x-low)<.01*(high-low)) or np.any((high-result.x)<.01*(high-low))),
                search_domain=dict(focal_pixels=[float(w/np.deg2rad(210)),float(w/np.deg2rad(90))],
                                   principal_point_fraction_of_image=.1),
                training_pairs=len(train),held_out_pairs=len(held),
                training_frames=sorted({t[k] for t in train for k in ['frame','next_frame']}),
                held_out_frames=sorted(held_frames),
                before=metrics(initial,held),after=metrics(result.x,held),train_after=metrics(result.x,train),
                relative_smallest_singular_value=float(singular[-1]/max(singular[0],1e-12)),
                limitations=['Pose and camera mounting errors can bias intrinsics.',
                             'Moving objects and false feature matches are robustly downweighted, not labeled.',
                             'Spherical epipolar consistency is not a metric reprojection accuracy certificate.'])
    warnings=[]
    if not report['optimizer_success']:warnings.append('Optimizer did not converge')
    if report['bound_reached']:warnings.append('Fit reached a search bound')
    if report['after']['inverse_support_fraction']<1: warnings.append('Held-out feature rays leave the invertible lens domain')
    if report['after']['median_sampson_px']>=report['before']['median_sampson_px'] or report['after']['p90_sampson_px']>=report['before']['p90_sampson_px']:
        warnings.append('Held-out geometric error did not improve in both median and p90')
    if report['relative_smallest_singular_value']<.001: warnings.append('Geometry or clock offset is weakly observable')
    report['warnings']=warnings
    if warnings:report['status']='rejected'
    return k,d,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording');p.add_argument('camera');p.add_argument('--start',type=float,default=5)
    p.add_argument('--seconds',type=float,default=40);p.add_argument('--frames',type=int,default=40)
    p.add_argument('--fovs',default='140,172');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit-clock-offset',action='store_true',help='Experimental camera-to-odometry time offset, +/-0.5 seconds')
    a=p.parse_args()
    try:fovs=[float(f) for f in a.fovs.split(',')]
    except ValueError:p.error('--fovs must contain numbers')
    if len(set(fovs))<2 or any(not 90<f<210 for f in fovs):p.error('Use at least two distinct FOVs between 90 and 210')
    if a.start<0 or a.seconds<=0 or a.frames<12:p.error('Need start>=0, seconds>0, frames>=12')
    a.out.mkdir(parents=True,exist_ok=False)
    pairs,edges=read_motion_frames(a.recording,a.camera,frames=a.frames,start=a.start,seconds=a.seconds)
    camera=a.camera
    mounting=resolve_tf(edges,'base_link',pairs[0]['camera_frame'])
    history=attach_motion_reference(pairs,a.recording,edges)
    if a.fit_clock_offset and not history:raise ValueError("Clock fitting requires a direct map <- base_link odometry edge")
    tracks=collect_tracks(pairs,mounting)
    print(f'{len(tracks)} translated image pairs, {sum(len(t["first"]) for t in tracks)} mutual feature matches',flush=True)
    (a.out/'tracks.json').write_text(json.dumps([{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in t.items()} for t in tracks]))
    h,w=pairs[0]['image'].shape[:2]
    paths=[]
    for fov in fovs:
        focal=w/np.deg2rad(fov);K=np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]])
        k,d,report=fit_tracks(tracks,K,np.zeros(4),(h,w),pose_history=history if a.fit_clock_offset else None,mounting=mounting)
        path=a.out/f'seed_{fov:g}.json'
        path.write_text(json.dumps(dict(camera=camera,width=w,height=h,K=k.ravel().tolist(),D=d.tolist(),
                                       T_camera_lidar=mounting.tolist(),distortion_model='equidistant',
                                       recording=a.recording,pose_reference_frame="map",window=[a.start,a.start+a.seconds],**report),indent=2))
        paths.append(path);print(json.dumps(dict(fov=fov,**report)),flush=True)
    from calibration.stability import compare
    (a.out/'stability.json').write_text(json.dumps(compare(paths),indent=2))


if __name__=='__main__':main()

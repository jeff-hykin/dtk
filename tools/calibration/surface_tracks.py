"""Constrain image tracks by intersection with locally planar LiDAR surfaces."""
import numpy as np
from scipy.spatial import cKDTree
from calibration.edges import project_visible
from calibration.fit import project, rays, transformed
from calibration.motion_fit import collect_tracks


def collect(pairs, K, D, T, model, span=1):
    if any("T_body_reference" not in pair for pair in pairs):
        raise ValueError("Surface tracks need synchronized live scans and rigid-motion TF")
    tracks = []
    for track in collect_tracks(pairs,T,span=span):
        pair = pairs[track['frame']]
        uv, visible = project_visible(pair['points'], pair['image'].shape,
            dict(K=K,D=D,T_camera_lidar=T,distortion_model=model))
        if visible.sum() < 8:
            continue
        xyz = transformed(pair['points'][visible],T)
        distances, neighbors = cKDTree(uv[visible]).query(track['first'], k=8)
        patches = xyz[neighbors]
        centers = patches.mean(axis=1)
        _, singular, vt = np.linalg.svd(patches-centers[:,None],full_matrices=False)
        normals = vt[:,-1]
        keep = ((distances[:,-1]<24) & (singular[:,1]>.025) &
                (singular[:,2]<.1*singular[:,1]) & (singular[:,0]<1.2) &
                (abs(np.sum(normals*centers,axis=1))>.25*np.linalg.norm(centers,axis=1)))
        ids = np.flatnonzero(keep)
        if len(ids) >= 6:
            ids = ids[np.linspace(0,len(ids)-1,min(96,len(ids)),dtype=int)]
            tracks.append(dict(frame=track['frame'],next_frame=track['next_frame'],
                first=track['first'][ids],second=track['second'][ids],relative=track['relative'],
                normals=normals[ids],offset=np.sum(normals[ids]*centers[ids],axis=1)))
    return tracks


def residual(track, K, D, model):
    unit = rays(track['first'],K,D,model)
    denom = np.sum(unit*track['normals'],axis=1)
    denom = np.where(abs(denom)<1e-6,np.where(denom<0,-1e-6,1e-6),denom)
    distance = track['offset']/denom
    second_xyz = transformed(unit*np.clip(distance,.1,80)[:,None],track['relative'])
    error = project(second_xyz,K,D,model)-track['second']
    return np.r_[error.ravel(),np.minimum(distance-.1,0),np.minimum(second_xyz[:,2]-.1,0)]

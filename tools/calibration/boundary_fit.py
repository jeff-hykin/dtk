"""Experimental fixed-mount refinement using LiDAR foreground boundaries."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt, map_coordinates
from calibration.edges import range_edges, project_visible
from calibration.fit import project, transformed


def refine(pairs, K, D, T, model):
    samples = []
    for pair in pairs:
        points = range_edges(pair['points'])
        gray = cv2.cvtColor(pair['image'], cv2.COLOR_BGR2GRAY)
        uv, valid = project_visible(points, gray.shape, dict(K=K, D=D, T_camera_lidar=T,
                                                              distortion_model=model))
        uv = uv[valid]
        if len(uv) < 20:
            continue
        edges = cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),60,150)
        distances = distance_transform_edt(edges == 0).astype('float32')
        near = map_coordinates(distances, uv.T[::-1], order=1) <= 30
        if near.sum() >= 20:
            samples.append((transformed(points[valid][near],T), distances))
    if len(samples) < 4:
        raise ValueError('Too few training frames with nearby LiDAR and image boundaries')
    def unpack(x):
        k = K.copy()
        k[0,0] += x[0]
        k[1,1] += x[1]
        k[:2,2] += x[2:]
        return k
    def residual(x):
        k = unpack(x)
        return np.concatenate([map_coordinates(dist, project(xyz,k,D,model).T[::-1],
            order=1,mode='nearest',output=float) for xyz,dist in samples])
    def jac(x):
        eye = np.eye(4)*.25
        return np.column_stack([(residual(x+step)-residual(x-step))/.5 for step in eye])
    result = least_squares(residual, np.zeros(4), jac=jac, bounds=(-16,16), loss='soft_l1', f_scale=3.)
    if not result.success:
        raise ValueError('LiDAR boundary refinement failed to converge')
    return unpack(result.x), dict(frames=len(samples), delta_pixels=result.x.tolist())

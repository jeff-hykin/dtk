"""Refine depth-based intrinsics using local contrast in LiDAR boundary alignment."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from calibration.edges import project_visible, range_edges
from calibration.fit import transformed


def boundary_points(pair):
    if "scan_to_camera" in pair:
        return transformed(range_edges(pair["scan_points"]), np.asarray(pair["scan_to_camera"]))
    return range_edges(pair["points"])


def distance_field(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 60, 150)
    return cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)


def refine(samples, K, D, T, model):
    """Fit shared focal multiplier and principal point on fixed training returns."""
    fields, offsets, weights = [], [], []
    shape = None
    for points, field in samples:
        if shape is not None and field.shape != shape:
            raise ValueError("Image dimensions changed during alignment")
        shape = field.shape
        h, w = shape
        uv, keep = project_visible(points, shape, dict(K=K, D=D, T_camera_lidar=T, distortion_model=model))
        uv = uv[keep]
        if len(uv) < 20:
            continue
        cells = np.floor(uv / [w, h] * [8, 5]).astype(int)
        _, ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        if len(counts) < 4:
            continue
        # Cap the influence of dense foreground clusters without overweighting singletons.
        weight = np.minimum(1., 8./counts[ids])
        weights.append(weight / weight.sum())
        offsets.append(uv - K[:2, 2])
        fields.append(field)
    if len(fields) < 4:
        raise ValueError("Need four training frames with distributed LiDAR foreground edges")
    scale = min(w, h) / 1080.
    bounds = np.array([.09, 72*scale, 72*scale])
    history = []
    def loss(x):
        f, dx, dy = x * bounds
        center = K[:2, 2] + [dx, dy]
        total = 0.
        for xy, field, wt in zip(offsets, fields, weights):
            uv = xy * (1+f) + center
            def response(coords):
                dist = map_coordinates(field, coords.T[::-1], order=1, mode="constant", cval=1e4)
                return 1./(1.+(dist/sigma)**2)
            aligned = response(uv)
            # Contrast against surrounding clutter at the current scale.
            local = sum(response(uv + delta) for delta in shifts) / 4
            valid = ((uv >= 0) & (uv < [w-1, h-1])).all(axis=1)
            total += wt @ np.where(valid, .5*local-aligned, 1.)
        return total / len(fields)

    x = np.zeros(3)
    for width in [24., 12., 6., 3.]:
        sigma = max(2., width*scale)
        shifts = np.array([[1,0],[-1,0],[0,1],[0,-1]]) * (2.5*sigma)
        initial = loss(x)
        step = np.minimum(.5, sigma / (bounds * [w/3, 1, 1]))
        simplex = np.vstack([x, x + np.diag(np.where(x>0, -step, step))])
        fit = minimize(loss, x, method='Nelder-Mead', bounds=[(-1, 1)]*3,
                       options=dict(initial_simplex=simplex, maxiter=180, xatol=1e-3, fatol=1e-6))
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError("Boundary contrast optimizer failed to converge")
        x = fit.x
        history.append(dict(scale_px=sigma, before=initial, after=fit.fun, delta=(x*bounds).tolist()))
    k = K.copy()
    k[0, 0] *= 1+x[0]*bounds[0]
    k[1, 1] *= 1+x[0]*bounds[0]
    k[:2, 2] += x[1:]*bounds[1:]
    return k, dict(frames=len(fields), points=sum(map(len, offsets)), stages=history,
                   at_bound=bool(np.max(abs(x)) > .99))

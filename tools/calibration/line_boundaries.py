"""Joint straight-line and LiDAR boundary refinement for square-pixel cameras."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from calibration.contrast import distance_field
from calibration.edges import boundary_points, project_visible
from calibration.fit import Geometry, project, radial_floor, rays, transformed


def arcs(image):
    """Split long native contours at sharp turns and suppress duplicate midpoints."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.25)
    contours, _ = cv2.findContours(cv2.Canny(gray, 35, 95), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    scale = min(gray.shape) / 1080
    step = max(6, round(24*scale))
    minimum = round(220*scale)
    margin = max(2, step//3)
    seen = set()
    for contour in contours:
        if len(contour) < max(minimum, 2*step+1):
            continue
        p = contour[:, 0, :].astype(float)
        delta = p[step:] - p[:-step]
        u, v = delta[step:], delta[:-step]
        turns = (u*v).sum(1) < .96*np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
        cuts = np.r_[0, np.flatnonzero(turns)+step, len(p)]
        for a, b in zip(cuts, cuts[1:]):
            if b-a < max(minimum, 25+2*margin):
                continue
            q = p[np.linspace(a+margin, b-1-margin, 25, dtype=int)]
            if np.linalg.norm(q[-1]-q[0]) < 200*scale:
                continue
            if q.min() < margin or (q >= np.array(gray.shape[::-1])-margin).any():
                continue
            key = tuple((q[12]//(10*scale)).astype(int))
            if key not in seen:
                seen.add(key)
                yield q


def line_errors(q, k, d, model):
    """Rays through a straight 3D segment share a plane through the optical center."""
    uv = q.reshape(-1, 2)
    unit, valid = rays(uv, k, d, model, return_valid=True)
    r = unit.reshape(len(q), -1, 3)
    normal = np.linalg.eigh(r.transpose(0, 2, 1) @ r)[1][:, :, 0]
    foot = r - (r*normal[:, None]).sum(2)[:, :, None]*normal[:, None]
    delta = project(foot.reshape(-1, 3), k, d, model) - uv
    rms = np.sqrt(np.mean(np.sum(delta.reshape(q.shape)**2, axis=2), axis=1))
    usable = valid.reshape(len(q), -1).all(1)
    return np.where(usable, rms, np.maximum(rms, 10.)), usable


class SharedLineGeometry(Geometry):
    """Keep fisheye search bounds independent of the preceding depth estimate."""
    def __init__(self, K, D, T, shape):
        if len(D) != 4 or np.any(D[2:] != 0):
            raise ValueError("Shared line refinement requires an equidistant lens with k3=k4=0")
        super().__init__(K, np.zeros(4), T, shape, common_domain=True)
        # Coordinate 5 measures distance above the monotonic k2 floor, with
        # zero at the undistorted lens for regularization. Its slope stays one
        # even if the preceding depth fit approached the floor.
        self.lower[5] = radial_floor(0.)
        self.upper[5] = .15
        self.bounds[5] = self.upper[5]
        self.start[4] = D[0]
        self.start[5] = D[1] - radial_floor(D[0]) + self.lower[5]
        if not np.isfinite(self.start).all() or np.any(self.start < self.lower) or np.any(self.start > self.upper):
            raise ValueError("Depth estimate falls outside the common monotonic line search domain")

    def unpack(self, x):
        k, d, t = super().unpack(x)
        d[1] = radial_floor(d[0]) + (x[5] - self.lower[5])
        return k, d, t


def refine(pairs, K, D, T, model, max_nfev=40, *, common_domain=False):
    shape = pairs[0]['image'].shape[:2]
    if common_domain and model == "equidistant":
        geometry = SharedLineGeometry(K, D, T, shape)
    else:
        geometry = Geometry(K, D, T, shape, common_domain=common_domain)
    seed = dict(K=K, D=D, T_camera_lidar=T, distortion_model=model)
    contours, blocks = [], []
    scale = min(shape)/1080
    for pair in pairs:
        image = pair['image']
        if image.shape[:2] != shape:
            raise ValueError("Image dimensions changed during line refinement")
        # Bound the number of residuals even for densely textured scenes.
        contours.extend(sorted(arcs(image), key=lambda q: -np.linalg.norm(q[-1]-q[0]))[:64])
        pts = boundary_points(pair)
        if len(pts) < 20:
            continue
        uv, mask = project_visible(pts, shape, seed)
        if mask.sum() < 20:
            continue
        _, ids, counts = np.unique(np.floor(uv[mask]/(128*scale)), axis=0,
                                   return_inverse=True, return_counts=True)
        w = np.minimum(1., 6./counts[ids])
        blocks.append((transformed(pts[mask], T), distance_field(image), np.sqrt(w/w.sum())))
    if len(blocks) < 4 or len(contours) < 20:
        raise ValueError("Need four LiDAR boundary frames and 20 long contours. Include straight architectural edges")
    q = np.asarray(contours)

    def residual(x):
        k, d, _ = geometry.unpack(x)
        err, _ = line_errors(q, k, d, model)
        terms = [np.sqrt(np.log1p(err**2)/len(q)), .06*x/geometry.bounds,
                 [(k[0, 0]-k[1, 1])/(45*scale)]]
        for pts, field, weights in blocks:
            uv = project(pts, k, d, model)
            dist = map_coordinates(field, uv.T[::-1], order=1, output=float,
                                   mode='constant', cval=200.)
            terms.append(2*weights*dist/np.hypot(dist, sigma)/np.sqrt(len(blocks)))
        return np.concatenate(terms)

    x = geometry.start
    stages = []
    for width in (30., 10., 4.):
        sigma = width*scale
        opt = least_squares(residual, x, bounds=(geometry.lower, geometry.upper),
                            max_nfev=max_nfev, ftol=1e-5)
        x = opt.x
        stages.append(dict(scale_px=sigma, success=opt.success, evaluations=opt.nfev,
                           cost=opt.cost, message=opt.message))
    k, d, _ = geometry.unpack(x)
    err, valid = line_errors(q, k, d, model)
    warnings = []
    if not opt.success:
        warnings.append("Line and LiDAR optimizer did not converge at the finest scale")
    if valid.mean() < .95:
        warnings.append("Fewer than 95% of contours invert on the fitted lens")
    if np.any(np.minimum(x-geometry.lower, geometry.upper-x) < .01*(geometry.upper-geometry.lower)):
        warnings.append("Line and LiDAR refinement reached a search bound")
    return k, d, dict(common_domain=common_domain, lines=len(q), boundary_frames=len(blocks), stages=stages,
                      median_line_error_px=float(np.median(err)), valid_fraction=float(valid.mean()),
                      warnings=warnings)

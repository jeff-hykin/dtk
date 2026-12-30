"""Fisheye projection and a bounded, robust inverse-range fit.

Depth is inferred on fixed perspective tiles. During one fit, candidate raw pixels
are mapped through the seed rectification to those tiles. Re-rendering between
outer iterations reduces the approximation from imperfect seed rectification.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def project(xyz, K, D, model):
    if model == "equidistant":
        radial = np.linalg.norm(xyz[:, :2], axis=1)
        theta = np.arctan2(radial, xyz[:, 2])
        t2 = theta * theta
        distorted = theta * (1 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3]))))
        normalized = xyz[:, :2] * (distorted / np.maximum(radial, 1e-12))[:, None]
        return normalized * [K[0, 0], K[1, 1]] + K[:2, 2]
    return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def rays(uv, K, D, model):
    if model != "equidistant":
        xy = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        xyz = np.column_stack([xy, np.ones(len(xy))])
        return xyz / np.linalg.norm(xyz, axis=1)[:, None]
    xy = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]]
    rd = np.linalg.norm(xy, axis=1)
    theta = np.minimum(rd, np.pi - 0.01)
    for _ in range(12):
        t2 = theta * theta
        fun = theta * (1 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3])))) - rd
        der = 1 + t2 * (3*D[0] + t2 * (5*D[1] + t2 * (7*D[2] + t2 * 9*D[3])))
        theta = np.clip(theta - fun / np.maximum(der, 0.05), 0, np.pi - 0.001)
    out = np.column_stack([xy * (np.sin(theta) / np.maximum(rd, 1e-12))[:, None], np.cos(theta)])
    out[rd < 1e-12] = [0, 0, 1]
    return out


def monotonic(D, angle):
    t2 = np.linspace(0, angle, 100)**2
    return 1 + t2 * (3*D[0] + t2 * (5*D[1] + t2 * (7*D[2] + t2 * 9*D[3])))


def transformed(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


def sample(array, uv):
    return map_coordinates(array, [uv[:, 1], uv[:, 0]], order=1, mode="nearest")


def tile_rotations():
    # tile->camera optical rotation, no Euler-axis convention hidden in config
    return [Rotation.from_rotvec(np.deg2rad([pitch, yaw, 0])).as_matrix()
            for pitch, yaw in [(0, 0), (0, -50), (0, 50), (-35, 0), (35, 0)]]


def tile_image(bgr, K, D, model, rotation, size=384, fov=80):
    focal = size / (2 * np.tan(np.deg2rad(fov / 2)))
    y, x = np.mgrid[:size, :size]
    directions = np.column_stack([(x.ravel() - (size-1)/2)/focal,
                                  (y.ravel() - (size-1)/2)/focal, np.ones(size*size)])
    uv = project(directions @ rotation.T, K, D, model)
    h, w = bgr.shape[:2]
    valid = (uv[:, 0] >= 1) & (uv[:, 0] < w-2) & (uv[:, 1] >= 1) & (uv[:, 1] < h-2)
    image = cv2.remap(bgr, uv[:, 0].reshape(size, size).astype("float32"),
                      uv[:, 1].reshape(size, size).astype("float32"), cv2.INTER_LINEAR)
    return image, valid.reshape(size, size), focal


@dataclass
class Observation:
    points: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    rotation: np.ndarray
    focal: float
    frame: int
    seed_K: np.ndarray
    seed_D: np.ndarray
    model: str
    image_size: tuple

    def values(self, K, D, T):
        xyz = transformed(self.points, T)
        uv_raw = project(xyz, K, D, self.model)
        unit = rays(uv_raw, self.seed_K, self.seed_D, self.model) @ self.rotation
        cosine = unit[:, 2]
        uv = unit[:, :2] / np.maximum(cosine[:, None], 0.01) * self.focal + (self.depth.shape[0]-1)/2
        d = sample(self.depth, uv)
        q = 1 / np.maximum(np.linalg.norm(xyz, axis=1), 0.1)
        h, w = self.image_size
        n = self.depth.shape[0]
        outside = (np.maximum(-uv, 0) + np.maximum(uv - (n-1), 0)).sum(1) / n
        outside += (np.maximum(-uv_raw, 0) / [w, h] + np.maximum(uv_raw - [w-1, h-1], 0)/[w, h]).sum(1)
        outside += np.maximum(0.05 - cosine, 0) + (1 - sample(self.valid.astype(float), uv))
        return d, cosine, q, outside


def observations(pairs, K, D, T, model, infer, output, size=384, max_points=800):
    result = []
    rng = np.random.default_rng(42)
    for index, pair in enumerate(pairs):
        xyz = transformed(pair["points"], T)
        distance = np.linalg.norm(xyz, axis=1)
        raw = project(xyz, K, D, model)
        h, w = pair["image"].shape[:2]
        camera_valid = ((distance > 0.5) & (distance < 60) & (raw[:, 0] >= 2) & (raw[:, 0] < w-3)
                        & (raw[:, 1] >= 2) & (raw[:, 1] < h-3))
        if model != "equidistant":
            camera_valid &= xyz[:, 2] > 0.1
        for tile, rotation in enumerate(tile_rotations()):
            view, mask, focal = tile_image(pair["image"], K, D, model, rotation, size)
            if mask.mean() < 0.45:
                continue
            local = xyz @ rotation
            uv = local[:, :2] / np.maximum(local[:, 2:], 0.01) * focal + (size-1)/2
            keep = camera_valid & (local[:, 2] > 0.1) & (uv.min(1) >= 4) & (uv.max(1) < size-5)
            ids = np.flatnonzero(keep)
            if len(ids) < 80:
                continue
            ids = ids[sample(mask.astype(float), uv[ids]) > 0.99]
            # Nearest point per 3x3 pixel cell: reject farther overlapping returns.
            cells = (uv[ids] // 3).astype(int)
            keys = cells[:, 1] * (size//3+1) + cells[:, 0]
            order = np.argsort(distance[ids])
            _, nearest = np.unique(keys[order], return_index=True)
            ids = ids[order[nearest]]
            if len(ids) < 80:
                continue
            if len(ids) > max_points:
                ids = rng.choice(ids, max_points, replace=False)
            print(f"Depth frame {index+1}/{len(pairs)}, tile {tile}, {len(ids)} points", flush=True)
            depth = np.asarray(infer(view), float)
            if depth.shape != mask.shape or not np.isfinite(depth).all():
                raise ValueError("Depth model returned invalid shape/values")
            scale = np.std(depth[mask])
            if scale < 1e-6:
                continue
            depth = (depth - np.median(depth[mask])) / scale
            cv2.imwrite(str(output / f"frame_{index:03d}_tile_{tile}.jpg"), view)
            result.append(Observation(pair["points"][ids], depth, mask, rotation, focal,
                                      index, K.copy(), D.copy(), model, (h, w)))
    return result


class Geometry:
    def __init__(self, K, D, T, size, fit_extrinsics=False):
        self.K, self.D, self.T = K.copy(), D.copy(), T.copy()
        self.h, self.w = size
        self.extrinsics = fit_extrinsics
        self.count = 12 if fit_extrinsics else 6
        self.bounds = np.array([0.22, 0.22, 0.06, 0.06, 0.12, 0.06] + ([0.12]*3 + [0.15]*3 if fit_extrinsics else []))

    def unpack(self, x):
        K, D, T = self.K.copy(), self.D.copy(), self.T.copy()
        K[0, 0] *= np.exp(x[0]); K[1, 1] *= np.exp(x[1])
        K[0, 2] += x[2]*self.w; K[1, 2] += x[3]*self.h
        D[:2] += x[4:6]
        if np.all(D[2:] == 0) and len(D) == 4:
            # For derivative 1+3*k1*u+5*k2*u^2, enforce >=0.06 on
            # u in [0, radians(100)^2]. Maximize the exact lower bound
            # on k2 at the endpoint and its interior stationary point.
            def lower_bound(k1):
                umax = np.deg2rad(100)**2
                locations = [umax]
                if k1 < 0:
                    stationary = -2*.94/(3*k1)
                    if stationary < umax:
                        locations.append(stationary)
                return max((-.94-3*k1*u)/(5*u*u) for u in locations)
            # Positive slack removes the flat region created by max(k2, floor).
            # The latent coordinate has unit derivative at the seed.
            seed_slack = self.D[1]-lower_bound(self.D[0])
            if seed_slack <= 0:
                raise ValueError("Seed fisheye must lie strictly inside the monotonic domain")
            D[1] = lower_bound(D[0]) + seed_slack*np.exp(x[5]/seed_slack)
        if self.extrinsics:
            R = Rotation.from_rotvec(x[6:9]).as_matrix()
            T[:3, :3] = R @ T[:3, :3]
            T[:3, 3] = R @ T[:3, 3] + x[9:12]
        return K, D, T


def affine_start(obs, K, D, T, subset=None):
    d, c, q, _ = obs.values(K, D, T)
    if subset is not None:
        d, c, q = d[subset], c[subset], q[subset]
    design = np.column_stack([d*c, c])
    a, b = np.linalg.lstsq(design, q, rcond=None)[0]
    a = max(a, 1e-4)
    return np.log(a), b


def fit(observations, geometry, max_nfev=100):
    train = [o for o in observations if o.frame % 4 != 3]
    held = [o for o in observations if o.frame % 4 == 3]
    if len({o.frame for o in train}) < 4 or len({o.frame for o in held}) < 1:
        raise ValueError("Need >=4 training frames and >=1 held-out frame with enough visible LiDAR")
    n = geometry.count
    x0 = np.r_[np.zeros(n), np.concatenate([affine_start(o, geometry.K, geometry.D, geometry.T) for o in train])]
    lower = np.r_[-geometry.bounds, np.tile([-12, -10], len(train))]
    upper = np.r_[geometry.bounds, np.tile([5, 10], len(train))]
    x0 = np.clip(x0, lower + 1e-8, upper - 1e-8)

    def residual(x, regularize=True):
        K, D, T = geometry.unpack(x)
        residuals = []
        for i, obs in enumerate(train):
            d, cosine, q, outside = obs.values(K, D, T)
            a, b = np.exp(x[n+2*i]), x[n+2*i+1]
            predicted = (a*d+b)*cosine
            norm = max(np.median(q), 0.02)
            residuals.extend([(predicted-q)/norm, outside*10, np.minimum(predicted, 0)/norm])
        if regularize:
            residuals.append(0.1*x[:n]/geometry.bounds)
            if train[0].model == "equidistant":
                residuals.append(10*np.minimum(monotonic(D, np.deg2rad(100))-0.05, 0))
        return np.concatenate(residuals)

    sparsity = lil_matrix((len(residual(x0)), len(x0)), dtype=int)
    row = 0
    for i, obs in enumerate(train):
        count = 3*len(obs.points)
        sparsity[row:row+count, :n] = 1
        sparsity[row:row+count, n+2*i:n+2*i+2] = 1
        row += count
    sparsity[row:, :n] = 1
    fit_result = least_squares(residual, x0, bounds=(lower, upper), loss="soft_l1",
                               f_scale=0.1, x_scale="jac", jac_sparsity=sparsity.tocsr(),
                               max_nfev=max_nfev, ftol=1e-6)
    K, D, T = geometry.unpack(fit_result.x)
    before = evaluate(held, geometry.K, geometry.D, geometry.T)
    after = evaluate(held, K, D, T)
    # Remove each tile's two nuisance directions before judging geometry rank.
    # Exclude priors, clipping penalties and monotonicity terms from this check.
    jac = fit_result.jac.toarray() if hasattr(fit_result.jac, "toarray") else fit_result.jac
    blocks = []
    row = 0
    for i, obs in enumerate(train):
        data = jac[row:row+len(obs.points)]
        A = data[:, :n] * geometry.bounds
        B = data[:, n+2*i:n+2*i+2]
        blocks.append(A-B @ np.linalg.lstsq(B,A,rcond=None)[0])
        row += 3*len(obs.points)
    singular = np.linalg.svd(np.vstack(blocks), compute_uv=False)
    ratio = float(singular[-1]/max(singular[0],1e-12))
    warnings = []
    constraint_active = train[0].model == "equidistant" and monotonic(D,np.deg2rad(100)).min() < .061
    if constraint_active:
        warnings.append("Fit approaches the monotonicity boundary; radial geometry needs independent validation")
    elif ratio < 1e-3:
        warnings.append("Geometry is weakly observable after removing per-view depth scale/offset")
    if not fit_result.success:
        warnings.append("Optimizer did not converge")
    if np.any(np.abs(fit_result.x[:n]) > geometry.bounds*0.95):
        warnings.append("Geometry reached a search bound; seed may be wrong or fit underconstrained")
    if after["median_relative_inverse_range_error"] >= before["median_relative_inverse_range_error"]:
        warnings.append("Held-out error did not improve")
    if after["valid_fraction"] < 0.95:
        warnings.append("More than 5% of held-out points leave valid image/tile support")
    if after["median_relative_inverse_range_error"] > 0.25:
        warnings.append("Held-out inverse-range error exceeds 25%")
    if train[0].model == "equidistant" and monotonic(D, np.deg2rad(100)).min() <= 0.05:
        warnings.append("Fisheye polynomial is not monotonic through 100 degrees off-axis")
    return K, D, T, dict(optimizer_success=bool(fit_result.success), optimizer_message=fit_result.message,
                         evaluations=fit_result.nfev, geometry_singular_values=singular.tolist(),
                         geometry_smallest_relative_singular_value=ratio, monotonicity_constraint_active=bool(constraint_active), training_frames=len({o.frame for o in train}),
                         held_out_frames=len({o.frame for o in held}), before=before, after=after,
                         warnings=warnings, status="candidate" if not warnings else "rejected")


def evaluate(observations, K, D, T):
    errors, valid = [], []
    for obs in observations:
        d, c, q, outside = obs.values(K, D, T)
        # Scale/shift estimated on half the points; score on the disjoint half.
        anchor = np.arange(len(d)) % 2 == 0
        a, b = affine_start(obs, K, D, T, anchor)
        predicted = (np.exp(a)*d+b)*c
        test = ~anchor
        errors.extend((np.abs(predicted[test]-q[test])/q[test]).tolist())
        valid.extend(((outside[test] < 1e-6) & (predicted[test] > 0)).tolist())
    return dict(median_relative_inverse_range_error=float(np.median(errors)),
                p90_relative_inverse_range_error=float(np.percentile(errors, 90)),
                valid_fraction=float(np.mean(valid)), points=len(errors))

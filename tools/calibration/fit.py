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


def inverse_domain(D):
    """End of the invertible radial branch connected to the optical axis."""
    roots=np.roots([9*D[3],7*D[2],5*D[1],3*D[0],1.])
    positive=[float(r.real) for r in roots if abs(r.imag)<1e-9 and r.real>0]
    limit=min(np.pi-.001,np.sqrt(min(positive)) if positive else np.pi-.001)
    t2=limit*limit
    radius=limit*(1+t2*(D[0]+t2*(D[1]+t2*(D[2]+t2*D[3]))))
    return limit,radius


def inverse_domain_excess(uv,K,D):
    _,maximum=inverse_domain(D)
    radius=np.linalg.norm((uv-K[:2,2])/[K[0,0],K[1,1]],axis=1)
    return np.maximum(radius-maximum,0)*np.sqrt(K[0,0]*K[1,1])


def rays(uv, K, D, model, return_valid=False):
    if model != "equidistant":
        from calibration.lens import unproject
        unit, valid = unproject(uv, K, D)
        return (unit, valid) if return_valid else unit
    xy = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]]
    rd = np.linalg.norm(xy, axis=1)
    limit,maximum=inverse_domain(D)
    valid=rd<=maximum
    desired=np.minimum(rd,maximum)
    lower=np.zeros_like(rd);upper=np.full_like(rd,limit)
    theta=np.minimum(desired,limit)
    # Safeguarded Newton stays on the unique branch through the optical axis.
    # Beyond its domain we return the boundary direction plus an invalid flag;
    # optimization callers must penalize inverse_domain_excess explicitly.
    for _ in range(32):
        t2=theta*theta
        fun=theta*(1+t2*(D[0]+t2*(D[1]+t2*(D[2]+t2*D[3]))))-desired
        if np.all(abs(fun)<1e-12):
            break
        der=1+t2*(3*D[0]+t2*(5*D[1]+t2*(7*D[2]+t2*9*D[3])))
        lower=np.where(fun<0,theta,lower);upper=np.where(fun>=0,theta,upper)
        trial=theta-fun/np.maximum(der,1e-12)
        trial=np.where((trial<=lower)|(trial>=upper),(lower+upper)/2,trial)
        theta=np.where(abs(fun)<1e-12,theta,trial)
    out = np.column_stack([xy * (np.sin(theta) / np.maximum(rd, 1e-12))[:, None], np.cos(theta)])
    out[rd < 1e-12] = [0, 0, 1]
    return (out,valid) if return_valid else out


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
        if self.model == "equidistant":
            outside += inverse_domain_excess(uv_raw,self.seed_K,self.seed_D)/max(h,w)
        return d, cosine, q, outside


def observations(pairs, K, D, T, model, infer, output, size=384, max_points=800, *, spatial_sampling=False):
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
            from calibration.lens import radial_limit
            camera_valid &= (xyz[:, 2] > .1) & (np.linalg.norm(xyz[:, :2], axis=1) <
                                               np.maximum(.01, xyz[:, 2])*radial_limit(D))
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
                if spatial_sampling:
                    # Round-robin over occupied tile regions so dense surfaces
                    # cannot consume the whole sampling budget.
                    shuffled = rng.permutation(ids)
                    grid = (uv[shuffled] * 8 / size).astype(int)
                    labels = grid[:, 0] + 8 * grid[:, 1]
                    rounds = np.empty(len(labels), dtype=int)
                    for cell in np.unique(labels):
                        selected = np.flatnonzero(labels == cell)
                        rounds[selected] = np.arange(len(selected))
                    ids = shuffled[np.argsort(rounds, kind="stable")[:max_points]]
                else:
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


def radial_floor(k1):
    umax = np.deg2rad(100)**2
    locations = [umax]
    if k1 < 0:
        stationary = -2*.94/(3*k1)
        if stationary < umax:
            locations.append(stationary)
    return max((-.94-3*k1*u)/(5*u*u) for u in locations)


def radial_slack(seed, step):
    """Extend the exponential smoothly for seeds near the derivative limit."""
    if seed <= 0:
        raise ValueError("Seed fisheye must lie strictly inside the monotonic domain")
    # Ordinary zero-distortion starts stay within +/-3 throughout the search.
    # Match value and slope at the joins. Neither tail needs a large exponent.
    if step > 3 * seed:
        return np.exp(3.) * (step - 2 * seed)
    if step < -3 * seed:
        return seed * np.exp(-3.) / (-2 - step / seed)
    return seed * np.exp(step / seed)


def radial_step(seed, slack):
    """Inverse of radial_slack for initializing the full fit from a radial fit."""
    if seed <= 0 or slack <= 0:
        raise ValueError("Radial search requires positive monotonicity slack")
    if slack > seed * np.exp(3.):
        return slack * np.exp(-3.) + 2 * seed
    if slack < seed * np.exp(-3.):
        return -seed * (2 + seed * np.exp(-3.) / slack)
    return seed * np.log(slack / seed)


class Geometry:
    def __init__(self, K, D, T, size, fit_extrinsics=False, common_domain=False):
        self.K, self.D, self.T = K.copy(), D.copy(), T.copy()
        self.reference_K=K.copy()
        self.h, self.w = size
        self.extrinsics = fit_extrinsics
        self.count = 12 if fit_extrinsics else 6
        self.bounds = np.array([0.22, 0.22, 0.06, 0.06, 0.12, 0.06] + ([0.12]*3 + [0.15]*3 if fit_extrinsics else []))
        self.lower=-self.bounds.copy();self.upper=self.bounds.copy()
        self.start=np.zeros(self.count)
        if common_domain:
            self.reference_K[0,0]=self.reference_K[1,1]=self.w/np.deg2rad(156)
            self.reference_K[:2,2]=[(self.w-1)/2,(self.h-1)/2]
            self.lower[:6]=[np.log(156/210),np.log(156/210),-.1,-.1,-.3,-.06]
            self.upper[:6]=[np.log(156/90),np.log(156/90),.1,.1,.3,.06]
            if len(D) == 5:
                # Pinhole starts share a centered 90 degree reference and absolute k1/k2.
                self.reference_K[0,0] = self.reference_K[1,1] = self.w/2
                self.lower[:6] = [np.log(1/np.tan(np.deg2rad(75)))]*2 + [-.1, -.1, -.65, -.25]
                self.upper[:6] = -self.lower[:6]
                self.D[:2] = 0
                self.start[4:6] = D[:2]
            self.bounds=np.maximum(abs(self.lower),abs(self.upper))
            self.start[:4]=[np.log(K[0,0]/self.reference_K[0,0]),np.log(K[1,1]/self.reference_K[1,1]),
                            (K[0,2]-self.reference_K[0,2])/self.w,(K[1,2]-self.reference_K[1,2])/self.h]
            if np.any(self.start<self.lower) or np.any(self.start>self.upper):
                raise ValueError("Seed is outside the shared physical search domain; it will not be silently clipped")


    def unpack(self, x):
        K, D, T = self.reference_K.copy(), self.D.copy(), self.T.copy()
        K[0, 0] *= np.exp(x[0]); K[1, 1] *= np.exp(x[1])
        K[0, 2] += x[2]*self.w; K[1, 2] += x[3]*self.h
        self._update_radial(D, x)
        if self.extrinsics:
            R = Rotation.from_rotvec(x[6:9]).as_matrix()
            T[:3, :3] = R @ T[:3, :3]
            T[:3, 3] = R @ T[:3, 3] + x[9:12]
        return K, D, T

    def _update_radial(self, D, x):
        D[:2] += x[4:6]
        if np.all(D[2:] == 0) and len(D) == 4:
            # For derivative 1+3*k1*u+5*k2*u^2, enforce >=0.06 on
            # u in [0, radians(100)^2]. Maximize the exact lower bound
            # on k2 at the endpoint and its interior stationary point.
            # Positive slack removes the flat region created by max(k2, floor).
            # The latent coordinate has unit derivative at the seed.
            seed_slack = self.D[1]-radial_floor(self.D[0])
            D[1] = radial_floor(D[0]) + radial_slack(seed_slack, x[5])


class RefinementGeometry(Geometry):
    """Use linear distance to the monotonicity boundary for fitted lens seeds."""
    def __init__(self, K, D, T, shape, fit_extrinsics=False, common_domain=True):
        if len(D) != 4 or np.any(D[2:] != 0):
            raise ValueError("Refinement requires an equidistant lens with k3=k4=0")
        super().__init__(K, np.zeros(4), T, shape, fit_extrinsics, common_domain)
        slack = D[1] - radial_floor(D[0])
        self.offset = -radial_floor(0.)
        self.start[5] = slack - self.offset
        if common_domain:
            # Use identical coordinates for all starts, centered on zero distortion.
            self.lower[5] = radial_floor(0.)
            self.upper[5] = .15
            self.bounds[5] = self.upper[5]
            self.start[4] = D[0]
        else:
            self.D[0] = D[0]
            # Shift both limits with the seed. Starting at zero on the lower
            # bound would collapse the optimizer's initial trust radius.
            self.lower[5] = max(-self.offset, self.start[5] - self.bounds[5])
            self.upper[5] = self.start[5] + self.bounds[5]
        if (not np.isfinite(D).all() or not np.isfinite(self.start).all() or slack < 0
                or np.any(self.start < self.lower) or np.any(self.start > self.upper)):
            raise ValueError("Depth estimate falls outside the monotonic refinement domain")

    def _update_radial(self, D, x):
        D[0] += x[4]
        D[1] = radial_floor(D[0]) + (x[5] + self.offset)


def affine_start(obs, K, D, T, subset=None):
    d, c, q, _ = obs.values(K, D, T)
    if subset is not None:
        d, c, q = d[subset], c[subset], q[subset]
    design = np.column_stack([d*c, c])
    a, b = np.linalg.lstsq(design, q, rcond=None)[0]
    a = max(a, 1e-4)
    return np.log(a), b


def fit(observations, geometry, max_nfev=100, surface_tracks=None, start=None):
    train = [o for o in observations if o.frame % 4 != 3]
    held = [o for o in observations if o.frame % 4 == 3]
    if len({o.frame for o in train}) < 4 or len({o.frame for o in held}) < 1:
        raise ValueError("Need >=4 training frames and >=1 held-out frame with enough visible LiDAR")
    tracks = []
    if surface_tracks is not None:
        from calibration.surface_tracks import residual as surface_residual
        frames = {o.frame for o in train}
        tracks = [t for t in surface_tracks if t["frame"] in frames and t["next_frame"] in frames]
    n = geometry.count
    start = geometry.start if start is None else start
    initial = geometry.unpack(start)
    x0 = np.r_[start, np.concatenate([affine_start(o, *initial) for o in train])]
    lower = np.r_[geometry.lower, np.tile([-12, -10], len(train))]
    upper = np.r_[geometry.upper, np.tile([5, 10], len(train))]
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
        for track in tracks:
            residuals.append(surface_residual(track, K, D, train[0].model)/20)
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
    if surface_tracks is not None and not tracks:
        warnings.append("No LiDAR-supported feature tracks contributed to this fit")
    constraint_active = train[0].model == "equidistant" and monotonic(D,np.deg2rad(100)).min() < .061
    if constraint_active:
        warnings.append("Fit approaches the monotonicity boundary; radial geometry needs independent validation")
    elif ratio < 1e-3:
        warnings.append("Geometry is weakly observable after removing per-view depth scale/offset")
    if not fit_result.success:
        warnings.append("Optimizer did not converge")
    if np.any(fit_result.x[:n]-geometry.lower < .01*(geometry.upper-geometry.lower)) or np.any(geometry.upper-fit_result.x[:n] < .01*(geometry.upper-geometry.lower)):
        warnings.append("Geometry reached a search bound; seed may be wrong or fit underconstrained")
    if after["median_relative_inverse_range_error"] >= before["median_relative_inverse_range_error"]:
        warnings.append("Held-out error did not improve")
    if after["valid_fraction"] < 0.95:
        warnings.append("More than 5% of held-out points leave valid image/tile support")
    if after["median_relative_inverse_range_error"] > 0.25:
        warnings.append("Held-out inverse-range error exceeds 25%")
    if train[0].model == "equidistant" and monotonic(D, np.deg2rad(100)).min() <= 0.05:
        warnings.append("Fisheye polynomial is not monotonic through 100 degrees off-axis")
    return K, D, T, dict(surface_track_pairs=len(tracks), surface_matches=sum(len(t["first"]) for t in tracks), optimizer_success=bool(fit_result.success), optimizer_message=fit_result.message,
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


@dataclass
class NativeObservation:
    points: np.ndarray
    depth: np.ndarray
    frame: int
    model: str = "plumb_bob"

    def values(self, K, D, T):
        xyz = transformed(self.points, T)
        uv = project(xyz, K, D, self.model)
        h, w = self.depth.shape
        distances = np.maximum(np.linalg.norm(xyz, axis=1), .1)
        outside = (np.maximum(-uv, 0)/[w,h] + np.maximum(uv-[w-1,h-1], 0)/[w,h]).sum(1)
        outside += np.maximum(.1-xyz[:,2], 0)
        return sample(self.depth, uv), xyz[:,2]/distances, 1/distances, outside


def native_observations(pairs, K, D, T, infer, max_points):
    result = []
    rng = np.random.default_rng(42)
    from calibration.lens import radial_limit
    limit = radial_limit(D)
    for index, pair in enumerate(pairs):
        image = pair['image']
        h, w = image.shape[:2]
        xyz = transformed(pair['points'], T)
        uv = project(xyz, K, D, 'plumb_bob')
        distance = np.linalg.norm(xyz, axis=1)
        ids = np.flatnonzero((xyz[:,2] > .1) &
                              (np.linalg.norm(xyz[:,:2],axis=1) < np.maximum(.01,xyz[:,2])*limit) &
                              (distance > .5) & (distance < 60) &
                              (uv > 3).all(1) & (uv < [w-4,h-4]).all(1))
        order = ids[np.argsort(distance[ids])]
        cells = (uv[order]//3).astype(int)
        _, first = np.unique(cells, axis=0, return_index=True)
        ids = order[first]
        if len(ids) < 80:
            continue
        if len(ids) > max_points:
            ids = rng.choice(ids, max_points, replace=False)
        depth = np.asarray(infer(image), dtype=float)
        if depth.shape != (h,w) or not np.isfinite(depth).all():
            raise ValueError("Invalid native image depth prediction")
        scale = np.std(depth)
        if scale > 1e-6:
            result.append(NativeObservation(pair['points'][ids], (depth-np.median(depth))/scale, index))
    return result

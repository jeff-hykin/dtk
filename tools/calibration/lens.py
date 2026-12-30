"""Radial lens conditioning and low-dimensional refinement."""
import numpy as np


def reduce_rational(d):
    """Cancel one nearly shared positive root, preserving unit slope at the origin."""
    num = np.r_[1., d[[0, 1, 4]]]
    den = np.r_[1., d[5:8]]
    roots = np.polynomial.polynomial.polyroots
    matches = [(a.real, b.real) for a in roots(num) for b in roots(den)
               if a.imag == b.imag == 0 and min(a.real, b.real) > 0
               and abs(a.real-b.real) < 1e-6 * b.real]
    if len(matches) != 1:
        raise ValueError("Expected one nearly cancelling positive rational root pair")
    a, b = matches[0]
    result = d.copy()
    for poly, root, ids in [(num, a, [0, 1, 4]), (den, b, [5, 6, 7])]:
        q, _ = np.polynomial.polynomial.polydiv(poly, [1., -1./root])
        result[ids] = np.pad(q[1:]/q[0], (0, 4-len(q)))
    return result, dict(original_D=d.tolist(), reduced_D=result.tolist(),
                        numerator_root_r2=float(a), denominator_root_r2=float(b))


def radial_limit(d):
    """First stationary point or pole of the radial part of an OpenCV lens."""
    d = np.pad(d, (0, 8-len(d)))
    p = np.polynomial.polynomial
    a = np.r_[1., d[[0, 1, 4]]]
    b = np.r_[1., d[5:8]]
    derivative = p.polysub(p.polymul(a * [1, 3, 5, 7], b),
                           p.polymul(a, b * (2*np.arange(len(b)))))
    return min((np.sqrt(r.real) for poly in (b, derivative) for r in p.polyroots(poly)
                if abs(r.imag) < 1e-8 and r.real > 0), default=np.inf)


def unproject(uv, k, d):
    """Invert on the central radial branch, including tangential corrections."""
    target = (np.asarray(uv, float)-k[:2, 2]) / [k[0, 0], k[1, 1]]
    bound = min(radial_limit(d)*(1-1e-9), 1e4)
    a, b, p, q, c, e, f, g = np.pad(d, (0, 8-len(d)))
    def distort(xy):
        x, y = xy.T
        t = x*x+y*y
        s = (1+t*(a+t*(b+t*c)))/(1+t*(e+t*(f+t*g)))
        return xy*s[:, None] + np.column_stack((2*p*x*y+q*(t+2*x*x), p*(t+2*y*y)+2*q*x*y))
    lo = np.zeros(len(target))
    hi = np.full_like(lo, bound)
    rd = np.linalg.norm(target, axis=1)
    for _ in range(60):
        r = (lo+hi)*.5
        t = r*r
        smaller = r*(1+t*(a+t*(b+t*c))) < rd*(1+t*(e+t*(f+t*g)))
        lo, hi = np.where(smaller, r, lo), np.where(smaller, hi, r)
    xy = target*(r/np.maximum(rd, 1e-16))[:, None]
    det = np.ones(len(xy))
    if p or q:
        for _ in range(8):
            pred = distort(xy)
            u, v = (pred-target).T
            if np.max(abs(pred-target), initial=0.) < 1e-12:
                break
            xx, yx = ((distort(xy+[1e-7, 0])-pred)*1e7).T
            xy_j, yy = ((distort(xy+[0, 1e-7])-pred)*1e7).T
            det = xx*yy-xy_j*yx
            xy -= np.column_stack((u*yy-v*xy_j, v*xx-u*yx))/np.maximum(det, 1e-10)[:, None]
    valid = ((np.linalg.norm(xy, axis=1) < bound) & (det > 0) &
             (np.linalg.norm(distort(xy)-target, axis=1) < 1e-7))
    xyz = np.column_stack((xy, np.ones(len(xy))))
    return xyz/np.linalg.norm(xyz, axis=1)[:, None], valid


class RadialGeometry:
    """Fit focal scale and first radial coefficient with fixed center, aspect and mount."""
    def __init__(self, K, D, T, size):
        self.K, self.D, self.T = K.copy(), D.copy(), T.copy()
        self.count = 2
        self.start = np.zeros(2)
        self.lower = np.array([-.35, -.12])
        self.upper = np.array([.35, .12])
        if len(D) == 4:
            u = np.linspace(.001, np.deg2rad(100)**2, 1024)
            self.lower[1] = max(self.lower[1], np.max(
                (-.94-u*u*(5*D[1]+u*(7*D[2]+9*u*D[3])))/(3*u))-D[0])
            self.lower[0], self.upper[0] = np.log(size[1]/(K[0,0]*np.deg2rad([210, 90])))
        if np.any(self.lower >= 0) or np.any(self.upper <= 0):
            raise ValueError("Radial seed outside physical search range")
        self.bounds = np.maximum(-self.lower, self.upper)

    def unpack(self, x):
        k, d = self.K.copy(), self.D.copy()
        k[0, 0] *= np.exp(x[0])
        k[1, 1] *= np.exp(x[0])
        d[0] += x[1]
        return k, d, self.T.copy()


def radial_search(observations, geometry):
    """Profile robust affine nuisance terms, then search a coarse 2D grid and refine."""
    from scipy.optimize import minimize
    from calibration.fit import project, transformed, sample, Observation
    obs = [o for o in observations if o.frame % 4 != 3]
    if len({o.frame for o in obs}) < 4:
        raise ValueError("Need four distinct training frames for radial search")
    tiled = isinstance(obs[0], Observation)
    model = obs[0].model
    if tiled and (model != 'equidistant' or any(np.any(o.seed_D) for o in obs)):
        raise ValueError("Radial tile search needs a fixed zero-distortion fisheye bank")
    xyz = transformed(np.concatenate([o.points for o in obs]), geometry.T)
    counts = np.array([len(o.points) for o in obs])
    idx = np.repeat(np.arange(len(obs)), counts)
    cuts = np.cumsum(counts)[:-1]
    q = 1/np.maximum(np.linalg.norm(xyz, axis=1), .1)
    q /= np.repeat([max(np.median(v), .02) for v in np.split(q, cuts)], counts)
    if tiled:
        rot = np.array([o.rotation for o in obs])[idx]
        k0 = obs[0].seed_K
        shape = obs[0].image_size
        focal = obs[0].focal
        n = obs[0].depth.shape[0]
        masks = [o.valid.astype(np.float32) for o in obs]
    else:
        shape = obs[0].depth.shape
        cosine_native = xyz[:,2]/np.linalg.norm(xyz, axis=1)
    h, w = shape

    def total(v):
        return np.bincount(idx, weights=v)

    def score(x):
        k, d, _ = geometry.unpack(x)
        raw = project(xyz, k, d, model)
        valid = ((raw >= 0) & (raw < [w-1,h-1])).all(1)
        if tiled:
            xy = (raw-k0[:2,2])/[k0[0,0], k0[1,1]]
            theta = np.linalg.norm(xy, axis=1)
            unit = np.column_stack((xy*np.sinc(theta/np.pi)[:,None], np.cos(theta)))
            local = np.einsum('ij,ijk->ik', unit, rot)
            cosine = local[:,2]
            uv = local[:,:2]/np.maximum(cosine[:,None], .01)*focal+(n-1)/2
            valid &= (cosine > .05) & ((uv >= 0) & (uv < n-1)).all(1)
            valid &= np.concatenate([sample(mask, pts) for mask, pts in zip(masks, np.split(uv, cuts))]) > .99
        else:
            cosine, uv = cosine_native, raw
        depth = np.concatenate([sample(o.depth, pts) for o, pts in zip(obs, np.split(uv, cuts))])
        # Variable projection. Fit scale and offset per tile without using
        # held-out frames or letting invalid samples influence the regression.
        weights = valid.astype(float)
        for _ in range(4):
            wc = weights*cosine
            u, v = wc*cosine, wc*q
            s, t, z = total(u)+1e-10, total(u*depth), total(v)
            slope = np.maximum(0., (total(v*depth)-t*z/s)/
                               np.maximum(total(u*depth**2)-t*t/s, 1e-10))
            error = (slope[idx]*depth+((z-t*slope)/s)[idx])*cosine-q
            weights = valid/np.sqrt(1+(error/.08)**2)
        loss = np.where(valid, np.minimum(np.hypot(error, .08)-.08, .4), .4)
        return np.mean(total(loss)/counts)

    grid = np.array(np.meshgrid(*[np.linspace(a,b,9) for a,b in
                    zip(geometry.lower, geometry.upper)])).reshape(2,-1).T
    starts = np.vstack([geometry.start, grid])
    values = np.array([score(x) for x in starts])
    best = starts[values.argmin()]
    result = minimize(score, best, method="Nelder-Mead",
                      bounds=list(zip(geometry.lower, geometry.upper)),
                      options=dict(xatol=1e-5, fatol=1e-8, maxiter=120))
    if not result.success:
        raise ValueError("Profiled radial search failed to converge")
    return result.x, dict(initial_loss=float(values[0]), grid_loss=float(values.min()),
                          refined_loss=float(result.fun), evaluations=len(values)+result.nfev)

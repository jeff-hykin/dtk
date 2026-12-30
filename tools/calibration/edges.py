"""Independent LiDAR range-boundary/image-edge diagnostics, with shifted controls.

This does not use inferred depth or optimize parameters. Texture edges can coincide
by chance, so low distances alone are not an accuracy certificate.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from calibration.fit import inverse_domain, project, transformed
from calibration.recording import read_recording


def range_edges(points):
    distance = np.linalg.norm(points, axis=1)
    points = points[np.isfinite(points).all(1) & (distance > 0.5) & (distance < 60)]
    if len(points) < 20:
        return np.empty((0, 3))
    distance = np.linalg.norm(points, axis=1)
    unit = points / distance[:, None]
    # Bound work deterministically. Keep every original point as a neighbor candidate.
    ids = np.linspace(0, len(points)-1, min(len(points), 20000), dtype=int)
    angular, neighbors = cKDTree(unit).query(unit[ids], k=8)
    angular, neighbors = angular[:, 1:], neighbors[:, 1:]
    jump = distance[neighbors] - distance[ids, None]
    boundary = ((angular > np.deg2rad(0.1)) & (angular < np.deg2rad(1.5)) &
                (jump > np.maximum(0.5, distance[ids, None]*0.15)))
    # Two farther neighbors reduce isolated-return contamination.
    return points[ids[boundary.sum(1) >= 2]]


def boundary_points(pair):
    if "scan_to_camera" in pair:
        return transformed(range_edges(pair["scan_points"]), np.asarray(pair["scan_to_camera"]))
    if "scan_origin" in pair:
        origin = np.asarray(pair["scan_origin"])
        return range_edges(pair["points"] - origin) + origin
    return range_edges(pair["points"])


def project_visible(points, shape, calibration):
    if len(points) == 0:
        return np.empty((0, 2)), np.zeros(0, dtype=bool)
    K = np.array(calibration['K']).reshape(3,3)
    D = np.array(calibration['D'])
    T = np.array(calibration['T_camera_lidar'])
    xyz = transformed(points, T)
    uv = project(xyz, K, D, calibration['distortion_model'])
    h, w = shape[:2]
    keep = ((uv[:,0] > 40) & (uv[:,0] < w-40) & (uv[:,1] > 40) & (uv[:,1] < h-40))
    if calibration['distortion_model'] == 'equidistant':
        angle = np.arctan2(np.linalg.norm(xyz[:, :2], axis=1), xyz[:, 2])
        keep &= angle < inverse_domain(D)[0]
    else:
        from calibration.lens import radial_limit
        keep &= (xyz[:,2] > 0) & (np.linalg.norm(xyz[:,:2],axis=1) <
                                   np.maximum(xyz[:,2],1e-12)*radial_limit(D))
    return uv, keep


MIN_PERIPHERAL = 30
MIN_CELLS = 10
MIN_SCORED = 6
MIN_RETURNS = 20


def coverage_bound(counts):
    """Shared visible returns are always a subset of the baseline-visible returns."""
    required = len(counts)//2 + 1
    upper = sum(int(n >= MIN_PERIPHERAL) for n in counts)
    scorable = sum(int(n >= MIN_RETURNS) for n in counts)
    possible = upper >= required and scorable >= MIN_SCORED
    return dict(status="not_ruled_out" if possible else "insufficient_baseline_returns",
                sampled_frames=len(counts), required_passing_frames=required,
                max_passing_frames=upper, max_scorable_frames=scorable,
                minimum_scorable_frames=MIN_SCORED, minimum_peripheral_points=MIN_PERIPHERAL)


def inspect_coverage(pairs, models):
    rows = [[] for _ in models]
    for pair in pairs:
        points = boundary_points(pair)
        h, w = pair["image"].shape[:2]
        for model, observations in zip(models, rows):
            uv, keep = project_visible(points, (h, w), model)
            uv = uv[keep]
            outer = np.max(np.abs(2*uv/[w, h]-1), axis=1) > .65
            cells = np.unique(np.floor(uv/[w, h]*[8, 5]), axis=0)
            observations.append(dict(timestamp=pair["ts"], visible=len(uv),
                                     peripheral=int(outer.sum()), occupied_cells=len(cells)))
    results = []
    for observations in rows:
        bound = coverage_bound([r["visible"] for r in observations])
        spread = sum(r["peripheral"] >= MIN_PERIPHERAL and r["occupied_cells"] >= MIN_CELLS
                     for r in observations)
        results.append(dict(**bound, baseline_spread_frames=spread, observations=observations))
    return results


def score(points, bgr, calibration):
    h, w = bgr.shape[:2]
    uv, keep = project_visible(points, bgr.shape, calibration)
    uv = uv[keep]
    if len(uv) < MIN_RETURNS:
        return dict(status='insufficient_edges', points=len(uv)), uv
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(5,5),1)
    edges = cv2.Canny(gray,60,150)
    distances = distance_transform_edt(edges == 0)
    def sampled(offset):
        q = uv + offset
        return map_coordinates(distances,[q[:,1],q[:,0]],order=1,mode='nearest')
    error = sampled([0,0])
    controls = [float(np.median(sampled(offset))) for offset in [[30,0],[-30,0],[0,30],[0,-30]]]
    peripheral = np.maximum(abs(uv[:,0]-w/2)/(w/2),abs(uv[:,1]-h/2)/(h/2)) > .65
    cells = np.floor(uv/[w,h]*[8,5]).astype(int)
    return dict(status='diagnostic',points=len(uv),median_px=float(np.median(error)),
                p90_px=float(np.percentile(error,90)),fraction_within_5px=float(np.mean(error<=5)),
                center_points=int((~peripheral).sum()),
                center_median_px=float(np.median(error[~peripheral])) if (~peripheral).any() else None,
                peripheral_points=int(peripheral.sum()),
                peripheral_median_px=float(np.median(error[peripheral])) if peripheral.any() else None,
                occupied_cells=int(len(np.unique(cells,axis=0))),total_cells=40,
                shifted_control_medians_px=controls,
                better_than_all_controls=bool(np.median(error)<min(controls))), uv


def passes_boundary_check(row):
    return (row.get("median_px", np.inf) <= 5 and row.get("occupied_cells", 0) >= MIN_CELLS
            and row.get("peripheral_points", 0) >= MIN_PERIPHERAL and row.get("better_than_all_controls", False))


def summarize_paired(rows, total_frames):
    passing = sum(passes_boundary_check(row["candidate"]) for row in rows)
    result = dict(frames=rows, total_frames=total_frames, unscored_frames=total_frames-len(rows),
                  passing_frames=passing, failed_frames=total_frames-passing,
                  absolute_check_passed=passing > total_frames/2 and len(rows) >= MIN_SCORED)
    if len(rows) < MIN_SCORED:
        return dict(result, status="insufficient_evidence")
    before, after = [float(np.median([row[key] for row in rows])) for key in ("before", "after")]
    improved = after < before and sum(row["after"] < row["before"] for row in rows) > len(rows)/2
    status = "no_consistent_gain"
    if improved:
        status = "improved" if result["absolute_check_passed"] else "insufficient_alignment"
    return dict(result, status=status, relative_improvement=improved, before_px=before, after_px=after)


def compare_baseline(pairs, baseline, candidate):
    rows, counts = [], []
    for pair in pairs:
        boundary = boundary_points(pair)
        image = pair['image']
        visible = project_visible(boundary, image.shape, baseline)[1]
        counts.append(int(visible.sum()))
        shared = visible & project_visible(boundary, image.shape, candidate)[1]
        if shared.sum() < MIN_RETURNS:
            continue
        before, after = [score(boundary[shared], image, model)[0] for model in (baseline, candidate)]
        rows.append(dict(timestamp=pair['ts'], points=int(shared.sum()), before=before['median_px'],
                         after=after['median_px'], baseline=before, candidate=after))
    return dict(summarize_paired(rows, len(pairs)), baseline_coverage=coverage_bound(counts),
                sampled_timestamps=[pair['ts'] for pair in pairs])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording');p.add_argument('camera');p.add_argument('calibrations',nargs='+')
    p.add_argument('--start',type=float,default=30);p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--motion-compensate',action='store_true')
    p.add_argument('--map-body-frame',help='Align a single static map through TF at each image timestamp')
    p.add_argument('--frames',type=int,default=16);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lidar')
    p.add_argument('--articulated-reference')
    p.add_argument('--livox-deskew', action='store_true')
    p.add_argument('--scan-arrival-latency', type=float)
    p.add_argument('--optical-frame')
    p.add_argument('--info-topic')
    p.add_argument('--clock',choices=('sensor','log'),default='sensor')
    p.add_argument('--max-dt',type=float,default=.04)
    a=p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    pairs,_,_,_,_=read_recording(a.recording,a.camera,a.lidar,clock=a.clock,tolerance=a.max_dt,frames=a.frames,start=a.start,seconds=a.seconds,motion_compensate=a.motion_compensate,map_body_frame=a.map_body_frame,
        articulated_reference=a.articulated_reference, deskew=a.livox_deskew, scan_latency=a.scan_arrival_latency,
        optical_frame=a.optical_frame, info_topic=a.info_topic)
    calibrations=[json.loads(Path(x).read_text()) for x in a.calibrations]
    results=[]
    for i,pair in enumerate(pairs):
        boundary=boundary_points(pair)
        for j,c in enumerate(calibrations):
            diagnostic,uv=score(boundary,pair['image'],c)
            results.append(dict(frame=i,timestamp=pair['ts'],calibration=a.calibrations[j],**diagnostic))
            overlay=pair['image'].copy()
            for xy in uv.astype(int): cv2.circle(overlay,tuple(xy),2,(0,255,255),-1)
            cv2.imwrite(str(a.out/f'candidate_{j}_frame_{i:03d}.jpg'),overlay)
    report=dict(status='diagnostic_only',map_body_frame=a.map_body_frame,motion_compensated=bool(a.motion_compensate or a.articulated_reference),
                articulated_reference=a.articulated_reference, livox_deskew=a.livox_deskew,
                scan_arrival_latency=a.scan_arrival_latency,window=[a.start,a.start+a.seconds],results=results,
                thresholds=dict(median_pixels=5,minimum_occupied_cells=10,minimum_peripheral_points=30),
                limitations=['Texture edges and sparse LiDAR boundaries are ambiguous.',
                             'Static scene and synchronized sensors required; motion can invalidate comparison.',
                             'This diagnostic is independent of Depth Anything but is not certified ground truth.'])
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(a.out/'report.json')


if __name__=='__main__': main()

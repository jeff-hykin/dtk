"""Persistent CPU housing preview. Actual USD geometry; simplified fixed lighting.
No native-renderer/PBR equivalence claimed. Serves only this page and generated PNG.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, io, json, time, sys
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from threading import Lock
from collections import OrderedDict
from urllib.parse import urlparse, parse_qs
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, Sdf

W=Path.cwd()
VISUALS=None
BASE=None
CLEAN_VISUALS=None
PRIM='/M20/base_link/fl_hipx/fl_hipy/fl_hipy/Mesh'
from weather_model import signed_edges, incident_edge_distance, edge_strip
from edge_stroke import convex_chains, sample_curves, curve_strokes, planar_face_patches, structural_contours, distributed_pressure

def sample_albedo(image, st, repeat_u=False):
    """Sample each source's own face-varying UVs; never reuse worn-atlas UVs."""
    if repeat_u:
        st=st.copy();st[:,0]%=1
    h,w=image.shape[:2];fx=np.clip(st[:,0]*w-.5,0,w-1);fy=np.clip((1-st[:,1])*h-.5,0,h-1);x0=fx.astype(int);y0=fy.astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1);tx=(fx-x0)[:,None];ty=(fy-y0)[:,None]
    return ((image[y0,x0]*(1-tx)+image[y0,x1]*tx)*(1-ty)+(image[y1,x0]*(1-tx)+image[y1,x1]*tx)*ty)/255


def prepare(size=640, scene=None, orbit=0, cancelled=lambda: False):
    started=time.perf_counter()
    if scene is None:
        root=Sdf.Layer.CreateAnonymous('.usda');root.subLayerPaths=[str(VISUALS),str(BASE)]
        stage=Usd.Stage.Open(root);prim=stage.GetPrimAtPath(PRIM);mesh=UsdGeom.Mesh(prim)
        points=np.asarray(mesh.GetPointsAttr().Get(),float);counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());uv=np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar('st').ComputeFlattened())
        cleanroot=Sdf.Layer.CreateAnonymous('.usda');cleanroot.subLayerPaths=[str(CLEAN_VISUALS),str(BASE)]
        cleanstage=Usd.Stage.Open(cleanroot);cleanprim=cleanstage.GetPrimAtPath(PRIM);cleanmesh=UsdGeom.Mesh(cleanprim)
        for actual,expected in [(np.asarray(cleanmesh.GetPointsAttr().Get()),points),(np.asarray(cleanmesh.GetFaceVertexCountsAttr().Get()),counts),(np.asarray(cleanmesh.GetFaceVertexIndicesAttr().Get()),indices)]:
            if not np.array_equal(actual,expected):raise ValueError('Clean and worn source mesh topology/points differ; cannot pair face UVs')
        cleanuv=np.asarray(UsdGeom.PrimvarsAPI(cleanprim).GetPrimvar('st').ComputeFlattened())
        asset=cleanstage.GetPrimAtPath('/M20/Looks/M20Look/Albedo').GetAttribute('inputs:file').Get()
        cleanimage=np.asarray(Image.open(asset.resolvedPath or CLEAN_VISUALS.parent/asset.path).convert('RGB'))
        triangles=[];tuv=[];clean_tuv=[];faces=[];offset=0
        for fi,count in enumerate(counts):
            for j in range(1,count-1):
                corners=offset+np.array([0,j,j+1]);triangles.append(indices[corners]);tuv.append(uv[corners]);clean_tuv.append(cleanuv[corners]);faces.append(fi)
            offset+=count
        image=np.asarray(Image.open(VISUALS.parent/'textures/weathered_albedo.png').convert('RGB'))
        edges=signed_edges(points,counts,indices,1e-6,np.ones(len(counts)),with_faces=True)
        patches=planar_face_patches(points,counts,indices)
        curve_edges=(edges[0],edges[1],edges[2],patches[edges[3]])
        scene=dict(patches=patches,curves=structural_contours(points,counts,indices,edges,patches),clean_tuv=clean_tuv,cleanimage=cleanimage,points=points,counts=counts,indices=indices,triangles=triangles,tuv=tuv,faces=faces,image=image,edges=edges)
    else:
        points,counts,indices,triangles,tuv,faces,image,edges=(scene[k] for k in ('points','counts','indices','triangles','tuv','faces','image','edges'))
    clean_tuv,cleanimage=scene["clean_tuv"],scene["cleanimage"]
    angle=np.deg2rad(orbit)
    eye=np.array([np.cos(angle)+np.sin(angle),np.sin(angle)-np.cos(angle),.8]);eye/=np.linalg.norm(eye);right=np.cross([0,0,1],eye);right/=np.linalg.norm(right);up=np.cross(eye,right)
    xy=np.stack([points@right,points@up],1);z=points@eye;lo=xy.min(0);scale=(size*(1-70/640))/max(xy.max(0)-lo);xy=(xy-(lo+xy.max(0))/2)*scale+size/2;xy[:,1]=size-xy[:,1]
    depth=np.full((size,size),-np.inf);pos=np.zeros((size,size,3),np.float32);normal=np.zeros_like(pos);stbuf=np.zeros((size,size,2),np.float32);face=np.full((size,size),-1,int)
    cleanstbuf=np.zeros_like(stbuf)
    for ti,(ids,st,cst,fi) in enumerate(zip(triangles,tuv,clean_tuv,faces)):
        if ti % 32 == 0 and cancelled():raise InterruptedError("superseded preview")
        a,b,c=xy[ids];n=np.cross(points[ids[1]]-points[ids[0]],points[ids[2]]-points[ids[0]]);n/=max(np.linalg.norm(n),1e-15)
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-8:continue
        mn=np.maximum(np.floor(np.minimum(np.minimum(a,b),c)).astype(int),0);mx=np.minimum(np.ceil(np.maximum(np.maximum(a,b),c)).astype(int),size-1)
        if np.any(mx<mn):continue
        yy,xx=np.mgrid[mn[1]:mx[1]+1,mn[0]:mx[0]+1];aa=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den;bb=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den;cc=1-aa-bb
        zz=aa*z[ids[0]]+bb*z[ids[1]]+cc*z[ids[2]];hit=(aa>=0)&(bb>=0)&(cc>=0)&(zz>depth[yy,xx])
        if not hit.any():continue
        Y,X=yy[hit],xx[hit];weights=np.stack([aa[hit],bb[hit],cc[hit]],1)
        pos[Y,X]=weights@points[ids];normal[Y,X]=n;stbuf[Y,X]=weights@st;cleanstbuf[Y,X]=weights@cst;face[Y,X]=fi;depth[Y,X]=zz[hit]
    valid=face>=0;p=pos[valid];n=normal[valid];st=stbuf[valid]
    color=sample_albedo(image,st)
    clean_color=sample_albedo(cleanimage,cleanstbuf[valid],repeat_u=True)
    # Actual face-owned geometric crease proximity, cached once.
    convex_distance=incident_edge_distance(p,face[valid],edges)
    curves=sample_curves(p,scene.get("patches",np.arange(len(counts)))[face[valid]],scene.get("curves") or convex_chains(edges))
    # One connected-surface geometric mask shared by hatch and along-edge patterns.
    # Raw per-triangle ownership used to chop curves at internal triangle borders.
    convex_distance=curves[0]
    edges=(edges[0],edges[1],np.abs(edges[2]),edges[3])
    distance=incident_edge_distance(p,face[valid],edges)
    light=np.array([-.3,-.7,1.]);light/=np.linalg.norm(light);illum=.48+.52*np.clip(n@light,0,1)
    # Dominant-plane object coordinates keep patterns on surfaces, not screen pixels.
    axis=np.argmax(np.abs(n),axis=1);u=np.choose(axis,[p[:,1],p[:,0],p[:,0]]);v=np.choose(axis,[p[:,2],p[:,2],p[:,1]])
    return dict(curves=curves,scene=scene,orbit=float(orbit)%360,visible_faces=np.unique(face[valid]),size=size,valid=valid,position=p,color=color,clean_color=clean_color,illum=illum,u=u,v=v,distance=distance,convex_distance=convex_distance,footprint=1/scale,startup=time.perf_counter()-started)

def hatch_gate(distance, convex_distance, illumination, zone, falloff, mode):
    """Edge modes have zero coverage beyond the chosen geometric band.

    Lighting may modulate ink within a band, but never admits distant pixels.
    Surface mode preserves the original shading-driven experiment.
    """
    shadow=np.clip((.84-illumination)/.3,0,1)
    if mode == 'surface':
        return np.maximum(np.clip(1-distance/zone,0,1)*.8,shadow*.65)
    d=convex_distance if mode == 'convex' else distance
    return np.clip(1-d/zone,0,1)**falloff


def contrast_ink(source, polarity='adaptive', dark=(.045,.04,.035), light=(.72,.70,.65)):
    """Choose ink from unlit source color, never from temporary shadow level.

    Adaptive polarity smoothly changes only the ink target; coverage is unchanged.
    """
    luminance=source @ np.array([.2126,.7152,.0722])
    weight=np.clip((.42-luminance)/.2,0,1)
    if polarity == 'light':weight=np.ones(len(source))
    elif polarity == 'dark':weight=np.zeros(len(source))
    return np.asarray(dark)+(np.asarray(light)-np.asarray(dark))*weight[:,None]


def composite_strokes(cache, params):
    def number(key,default,lo,hi):return np.clip(float(params.get(key,default)),lo,hi)
    strength=number('strength',.55,0,1);spacing=number('spacing',.0035,.001,.012);width=number('width',.0003,.00005,.001);angle=np.deg2rad(number('angle',35,0,180));zone=number('zone',.006,.002,.04);falloff=number('falloff',1.5,.5,4);cross=number('cross',.45,0,1)
    u,v=cache['u'],cache['v'];ca,sa=np.cos(angle),np.sin(angle)
    # Sparse 20–40mm surface patches, tapered line ends. Dark cavities/shadows
    # choose coverage; no broad albedo patches are added.
    along=ca*u+sa*v;across=-sa*u+ca*v
    cell=np.floor(along/.035);frac=(along/.035)%1
    taper=np.clip(np.minimum(frac-.12,.85-frac)/.15,0,1)
    group=((cell.astype(int)*13+np.floor(across/.025).astype(int)*7)%11)<5
    d=np.abs((across+spacing/2)%spacing-spacing/2)
    aa=cache['footprint']*.7
    line=np.clip((width*taper-d)/aa+.5,0,1)*group*(taper>0)
    d2=np.abs((along+spacing/2)%spacing-spacing/2)
    line2=np.clip((width*.8*taper-d2)/aa+.5,0,1)*group*(taper>0)
    shadow=np.clip((.84-cache['illum'])/.3,0,1)
    gate=hatch_gate(cache['distance'],cache['convex_distance'],cache['illum'],zone,falloff,params.get('mode','convex'))
    if params.get('pattern','hatch')=='edge':
        d,arc,chain,total=cache['curves']
        coverage=number('coverage',.7,0,.95);run=number('stroke_length',.14,.03,.3)
        ink=distributed_pressure(np.abs(d-.0015),arc,total,chain,width,cache['footprint'],coverage,run)*strength
        ink*=hatch_gate(cache['distance'],cache['convex_distance'],cache['illum'],zone,1,'convex')
    else:
        ink=np.maximum(line,line2*cross*shadow)*gate*strength
    source=cache['color' if params.get('base','clean')=='worn' else 'clean_color']
    polarity=params.get('contrast','adaptive')
    ink_color=contrast_ink(source,polarity)*cache['illum'][:,None]
    wear_amount=number('wear_amount',0,0,1)
    if wear_amount > 0:
        wear_width=number('wear_width',.0008,.0001,.004)
        breakup=number('wear_breakup',.6,0,1)
        seed=int(number('wear_seed',1,0,100))
        nick,_=edge_strip(cache['convex_distance'],cache['position'],wear_amount,seed,
            width=wear_width,footprint=cache['footprint'],coverage_fraction=1-.9*breakup)
        # Pale abrasion is localized by the same edge mask; no metalness change.
        under=contrast_ink(source,polarity,dark=(.22,.21,.20),light=(.58,.56,.52))
        source=source+(under-source)*(nick*wear_amount)[:,None]
    base=source*cache['illum'][:,None]
    result=base*(1-ink[:,None])+ink_color*ink[:,None]
    return result


def render(cache, params):
    started=time.perf_counter()
    result=composite_strokes(cache,params)
    image=np.full((cache['size'],cache['size'],3),235,np.uint8);image[cache['valid']]=(np.clip(result,0,1)*255).astype(np.uint8)
    output=io.BytesIO();Image.fromarray(image).save(output,format='PNG',compress_level=1)
    return output.getvalue(),(time.perf_counter()-started)*1000

PAGE='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Housing hatch preview</title><style>*{box-sizing:border-box}html,body{height:100%;overflow:hidden}body{font:14px system-ui;background:#ececec;color:#222;max-width:1000px;margin:0 auto;padding:12px;display:flex;flex-direction:column;gap:6px}h2{font-size:18px;margin:0}img{width:100%;height:100%;min-height:0;object-fit:contain;flex:1}#controls{display:grid;grid-template-columns:1fr 1fr;gap:5px 10px}label{display:block;font-size:12px}input{width:65%;vertical-align:middle;display:block}select{width:100%;font-size:11px;margin-top:3px}output{font-variant-numeric:tabular-nums}small{display:block;font-size:11px}button{padding:5px;align-self:flex-start}#status{font-size:11px;margin:0;min-height:26px}@media(min-width:700px) and (max-height:650px){body{gap:3px;padding:8px}small{font-size:10px}label{font-size:11px}input{height:12px;margin:1px 0}#controls{gap:2px 6px;grid-template-columns:repeat(4,1fr)}body{display:grid;grid-template-columns:390px 1fr;grid-template-rows:auto auto auto auto 1fr}img{grid-column:2;grid-row:1/6}#controls{grid-column:1}#status{align-self:start}}</style><h2>Housing hatch preview</h2><small>Actual M20 housing. Clean original or previous baked-wear texture. Live wear and hatch affect color only. Simplified CPU lighting, not native PBR. Tires and source assets are untouched.</small><div id="controls"><label>pattern<select name="pattern"><option value="edge">Along-edge strokes</option><option value="hatch">Surface hatch</option></select></label><label>ink contrast<select name="contrast"><option value="adaptive">Adaptive</option><option value="light">Light scuffs</option><option value="dark">Dark ink</option></select></label><label>base appearance<select name="base"><option value="clean">Clean original</option><option value="worn">Baked reference (fixed)</option></select></label><label>placement<select name="mode"><option value="convex">Convex edges only</option><option value="crease">All sharp creases only</option><option value="surface">Original surface + shadow</option></select></label></div><button onclick="document.querySelector('[name=strength]').value=0;document.querySelector('[name=wear_amount]').value=0;update()">Added effects off</button><p id="status"></p><img id="preview"><script>let specs=[['orbit',0,360,1,87],['strength',0,1,.01,.79],['spacing',.001,.012,.0001,.0035],['width',.00005,.002,.00005,.0008],['angle',0,180,1,35],['zone',.002,.04,.001,.006],['falloff',.5,4,.1,1.5],['cross',0,1,.01,.45],['wear_amount',0,1,.01,0],['wear_width',.0001,.004,.0001,.0008],['wear_breakup',0,1,.01,.6],['wear_seed',0,100,1,1],['coverage',0,.95,.01,.7],['stroke_length',.03,.3,.005,.14]];for(let [n,a,b,s,v]of specs)controls.innerHTML+=`<label>${({coverage:'contour coverage',stroke_length:'stroke length (m)',wear_amount:'wear amount',wear_width:'wear band (m)',wear_breakup:'wear breakup',wear_seed:'wear seed',orbit:'rotation (degrees)',zone:'edge band (m)',width:'stroke half-width (m)',falloff:'edge falloff'})[n]||n} <input type=range name=${n} min=${a} max=${b} step=${s} value=${v}><output>${v}</output></label>`;let revision=0,timer=null,controllers=[],currentURL=null;const client=Date.now().toString(36)+Math.random().toString(36).slice(2);window.previewTimes=[];window.previewCount=0;window.previewResults=[];
function values(){let q=new URLSearchParams;document.querySelectorAll('input,select').forEach(e=>{q.set(e.name,e.value);if(e.nextElementSibling)e.nextElementSibling.value=e.value});return q}
async function requestFrame(q,rev,size){let controller=new AbortController;controllers.push(controller);q=new URLSearchParams(q);q.set('revision',rev);q.set('client',client);q.set('size',size);let t=performance.now();try{let r=await fetch('/render?'+q,{signal:controller.signal});if(!r.ok)return;let ms=r.headers.get('X-Compute-Ms'),blob=await r.blob();if(rev!==revision)return;let url=URL.createObjectURL(blob),decoded=new Image;decoded.src=url;await decoded.decode();if(rev!==revision){URL.revokeObjectURL(url);return}preview.src=url;if(currentURL)URL.revokeObjectURL(currentURL);currentURL=url;let elapsed=performance.now()-t;document.getElementById('status').textContent=`${size===640?'Quick':'Refined'} ${size}×${size} · CPU ${ms} ms · request + decode ${elapsed.toFixed(0)} ms`;window.previewTimes.push(elapsed);window.previewCount++;window.previewResults.push({revision:rev,size,elapsed});if(size===640)timer=setTimeout(()=>{if(rev===revision)requestFrame(q,rev,1280)},300)}catch(e){if(e.name!=='AbortError')document.getElementById('status').textContent='Preview failed: '+e.message}finally{controllers=controllers.filter(c=>c!==controller)}}
function update(){let contour=document.querySelector('[name=pattern]').value==='edge';['mode','spacing','angle','falloff','cross'].forEach(n=>document.querySelector('[name='+n+']').disabled=contour);['coverage','stroke_length'].forEach(n=>document.querySelector('[name='+n+']').disabled=!contour);revision++;clearTimeout(timer);controllers.forEach(c=>c.abort());controllers=[];requestFrame(values(),revision,640)}document.querySelectorAll('input,select').forEach(e=>e.oninput=update);update()</script>'''

def main():
    global W,VISUALS,BASE,PRIM,CLEAN_VISUALS
    ap=argparse.ArgumentParser();ap.add_argument('--visuals',type=Path,required=True);ap.add_argument('--clean-visuals',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--prim',default=PRIM);ap.add_argument('--port',type=int,default=8791);ap.add_argument('--benchmark',action='store_true');args=ap.parse_args();W=args.output_dir.resolve();W.mkdir(parents=True,exist_ok=True);VISUALS=args.visuals.resolve();BASE=args.base.resolve();CLEAN_VISUALS=args.clean_visuals.resolve();PRIM=args.prim;cache=prepare();print(json.dumps({'startup_seconds':cache['startup'],'pixels':int(cache['valid'].sum())}),flush=True)
    if args.benchmark:
        times=[]
        for i,strength in enumerate([0,.3,.55,.8]*3):
            data,ms=render(cache,{'strength':strength});times.append(ms)
            if i<4:(W/f'hatch_live_{i}.png').write_bytes(data)
        report={'startup_seconds':cache['startup'],'render_png_ms':times,'median_ms':float(np.median(times))};(W/'hatch_live_timing.json').write_text(json.dumps(report,indent=2));print(report);return
    lock=Lock();latest={};views=OrderedDict({(0.,640):cache});scene=cache['scene']
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlparse(self.path)
            if url.path=='/':data=PAGE.encode();mime='text/html';ms=0
            elif url.path=='/render':
                params={k:v[0] for k,v in parse_qs(url.query).items()}
                started=time.perf_counter();orbit=float(params.get('orbit',0))%360
                size=1280 if int(params.get('size',640))==1280 else 640
                client=params.get('client','direct');rev=int(params.get('revision',0))
                with lock:
                    latest[client]=max(rev,latest.get(client,0));view=views.get((orbit,size))
                def cancelled():
                    with lock:return latest.get(client,0)>rev
                try:
                    if cancelled():raise InterruptedError()
                    if view is None:
                        view=prepare(size=size,scene=scene,orbit=orbit,cancelled=cancelled)
                        if cancelled():raise InterruptedError()
                        with lock:
                            views[(orbit,size)]=view
                            while len(views)>3:views.popitem(last=False)
                    data,_=render(view,params)
                    if cancelled():raise InterruptedError()
                    ms=(time.perf_counter()-started)*1000;mime='image/png'
                except InterruptedError:
                    self.send_response(409);self.end_headers();return
            else:self.send_error(404);return
            try:
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('X-Compute-Ms',f'{ms:.1f}');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
    ThreadingHTTPServer(('0.0.0.0',args.port),Handler).serve_forever()
if __name__=='__main__':main()

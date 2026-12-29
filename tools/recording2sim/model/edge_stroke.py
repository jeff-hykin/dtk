"""Face-owned stroke coordinates along connected true convex mesh edges."""
import numpy as np


def convex_chains(edges):
    a,b,bend,owners=edges
    length=np.linalg.norm(b-a,axis=1)
    keep=(bend>=20)&(length>.0001)
    a,b,owners,length=a[keep],b[keep],owners[keep],length[keep]
    tangent=(b-a)/np.maximum(length[:,None],1e-20)
    nodes={}
    for i in range(len(a)):
        for end,point in enumerate((a[i],b[i])):
            nodes.setdefault(tuple(np.round(point/1e-6).astype(int)),[]).append((i,end))
    links={}
    for ends in nodes.values():
        candidates=[]
        for j,(i,side) in enumerate(ends):
            for k,other in ends[j+1:]:
                dot=(tangent[i]*(1 if side==0 else -1))@(tangent[k]*(1 if other==0 else -1))
                if dot < -.7:candidates.append((dot,(i,side),(k,other)))
        for _,x,y in sorted(candidates):
            if x not in links and y not in links:links[x]=y;links[y]=x
    offset=np.zeros(len(a));reverse=np.zeros(len(a),bool);chain=np.full(len(a),-1,int);totals=[]
    for first in range(len(a)):
        if chain[first]>=0:continue
        # Find an open end before traversing; otherwise this is a closed curve.
        edge,side=first,0;seen=set()
        while (edge,side) in links and edge not in seen:
            seen.add(edge);edge,other=links[(edge,side)];side=1-other
        if edge in seen:edge,side=first,0
        total=0.;members=[]
        while chain[edge]<0:
            chain[edge]=len(totals);offset[edge]=total;reverse[edge]=side==1;members.append(edge);total+=length[edge]
            nxt=links.get((edge,1-side))
            if nxt is None:break
            edge,side=nxt
        totals.append(total)
    return dict(a=a,b=b,owners=owners,length=length,offset=offset,reverse=reverse,chain=chain,total=np.asarray(totals))


def sample_curves(pos,face_ids,curves):
    a,b,owners=(curves[k] for k in ('a','b','owners'))
    out=np.full(len(pos),np.inf,np.float32);arc=np.zeros(len(pos));ids=np.zeros(len(pos),int);total=np.zeros(len(pos))
    if not len(a):return out,arc,ids,total
    pairs=np.unique(np.stack([owners.ravel(),np.repeat(np.arange(len(a)),2)],1),axis=0)
    order=np.argsort(face_ids,kind='stable');faces,starts,counts=np.unique(face_ids[order],return_index=True,return_counts=True)
    perface={int(f):order[t:t+c] for f,t,c in zip(faces,starts,counts)}
    for f in np.unique(pairs[:,0]):
        selected=perface.get(int(f))
        if selected is None:continue
        e=pairs[pairs[:,0]==f,1];e=e[curves['total'][curves['chain'][e]]>=.025]
        if not len(e):continue
        if len(e)>32:
            from scipy.spatial import cKDTree
            _,near=cKDTree((a[e]+b[e])*.5).query(pos[selected],k=4,workers=1)
            candidates=e[near]
        else:candidates=np.broadcast_to(e,(len(selected),len(e)))
        q=pos[selected,None,:]-a[candidates];ab=b[candidates]-a[candidates]
        t=np.clip((q*ab).sum(2)/np.maximum((ab*ab).sum(2),1e-20),0,1)
        d=np.linalg.norm(q-t[:,:,None]*ab,axis=2);nearest=d.argmin(1);edge=candidates[np.arange(len(selected)),nearest];tt=t[np.arange(len(selected)),nearest]
        out[selected]=d[np.arange(len(selected)),nearest]
        arc[selected]=curves['offset'][edge]+np.where(curves['reverse'][edge],1-tt,tt)*curves['length'][edge]
        ids[selected]=curves['chain'][edge];total[selected]=curves['total'][ids[selected]]
    return out,arc,ids,total


def curve_strokes(distance,arc,chain,total,width,footprint,inset=.0015):
    """One pressure-shaped run along a coherent curve, not repeated dashes.

    Width grows continuously toward the middle and tapers to zero at both ends.
    Only long structural curves participate; micro-CAD details remain clean.
    """
    # A single broad arc covers most of a chain; no periodic dash frequency.
    run=np.minimum(.18,total*.75)
    centered=(arc%np.maximum(total,1e-12))-total/2
    t=(centered+run/2)/np.maximum(run,1e-12)
    pressure=np.sin(np.pi*np.clip(t,0,1))**.8
    active=(t>0)&(t<1)&(total>=.08)
    w=width*pressure
    return np.clip((w-np.abs(distance-inset))/np.maximum(footprint,.0001)+.5,0,1)*active


def planar_face_patches(points,counts,indices):
    """Connect coplanar neighboring faces, never nearby disconnected surfaces."""
    starts=np.r_[0,np.cumsum(counts)[:-1]]
    normals=np.cross(points[indices[starts+1]]-points[indices[starts]],points[indices[starts+2]]-points[indices[starts]])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    _,weld=np.unique(np.round(points/1e-6).astype(np.int64),axis=0,return_inverse=True)
    parent=np.arange(len(counts));edges={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for face,(start,count) in enumerate(zip(starts,counts)):
        verts=weld[indices[start:start+count]]
        for a,b in zip(verts,np.roll(verts,-1)):
            key=(min(a,b),max(a,b))
            if key in edges:
                other=edges[key]
                if normals[face]@normals[other]>.98:parent[root(face)]=root(other)
            else:edges[key]=face
    return np.array([root(i) for i in range(len(counts))])


def structural_contours(points,counts,indices,edges,patches):
    """Suitable long convex boundaries of each substantial connected surface patch.

    Smooth resampling removes CAD tessellation kinks while keeping the stroke
    attached to that surface patch. Tiny bolt loops are omitted.
    """
    from scipy.interpolate import splprep,splev
    starts=np.r_[0,np.cumsum(counts)[:-1]];area=np.zeros(len(counts))
    for k in range(1,int(counts.max())-1):
        f=np.where(counts>k+1)[0]
        area[f]+=.5*np.linalg.norm(np.cross(points[indices[starts[f]+k]]-points[indices[starts[f]]],points[indices[starts[f]+k+1]]-points[indices[starts[f]]]),axis=1)
    areas=np.bincount(patches,weights=area);all_a=[];all_b=[];all_owner=[];offsets=[];lengths=[];chain_ids=[];totals=[]
    a,b,bend,owners=edges
    for patch in np.where(areas>.00005)[0]:
        chosen=np.any(patches[owners]==patch,axis=1)&(bend>=20)
        if not chosen.any():continue
        c=convex_chains((a[chosen],b[chosen],bend[chosen],np.full((chosen.sum(),2),patch)))
        if not len(c['total']):continue
        for chain in np.where(c['total']>=.025)[0]:
            sel=np.where(c['chain']==chain)[0]
            if c['total'][chain]<.025:continue
            sel=sel[np.argsort(c['offset'][sel])]
            vertices=np.where(c['reverse'][sel,None],c['b'][sel],c['a'][sel])
            last=c['a'][sel[-1]] if c['reverse'][sel[-1]] else c['b'][sel[-1]]
            vertices=np.r_[vertices,last[None]]
            keep=np.r_[True,np.linalg.norm(np.diff(vertices,axis=0),axis=1)>1e-7];vertices=vertices[keep]
            if len(vertices)<2:continue
            closed=np.linalg.norm(vertices[-1]-vertices[0])<1e-5
            try:
                tck,_=splprep(vertices.T,s=len(vertices)*(.0002**2),k=min(3,len(vertices)-1),per=int(closed))
                smooth=np.asarray(splev(np.linspace(0,1,max(30,int(c['total'][chain]/.0008))),tck)).T
            except ValueError:smooth=vertices
            aa,bb=smooth[:-1],smooth[1:];ll=np.linalg.norm(bb-aa,axis=1)
            all_a.extend(aa);all_b.extend(bb);all_owner.extend([[patch,patch]]*len(aa));lengths.extend(ll);offsets.extend(np.r_[0,np.cumsum(ll)[:-1]]);chain_ids.extend([len(totals)]*len(aa));totals.append(ll.sum())
    return dict(a=np.asarray(all_a).reshape(-1,3),b=np.asarray(all_b).reshape(-1,3),owners=np.asarray(all_owner,dtype=int).reshape(-1,2),length=np.asarray(lengths),offset=np.asarray(offsets),reverse=np.zeros(len(lengths),bool),chain=np.asarray(chain_ids,int),total=np.asarray(totals))


def distributed_pressure(distance,arc,total,chain,width,footprint,coverage=.7,stroke_length=.14):
    """Deterministic pressure-shaped runs distributed around complete contours."""
    if coverage<=0:return np.zeros(len(distance))
    runs=np.maximum(1,np.ceil(total*coverage/stroke_length))
    phase=arc/np.maximum(total,1e-12)*runs+(chain*.61803398875)%1
    cell=np.floor(phase)
    variation=(np.sin((cell+chain*17)*12.9898)*43758.5453)%1
    span=np.minimum(.95,coverage*(.85+.3*variation))
    t=((phase%1)-(1-span)/2)/np.maximum(span,1e-12)
    pressure=np.sin(np.pi*np.clip(t,0,1))**.85
    w=width*pressure*(.85+.3*variation)
    return np.clip((w-distance)/np.maximum(footprint,.0001)+.5,0,1)*(t>0)*(t<1)

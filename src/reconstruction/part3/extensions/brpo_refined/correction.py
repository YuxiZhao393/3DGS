"""Training-reference-only observation correction, with explicit identity fallbacks.

The optional smooth image warp borrows Video-to-World's observation alignment
idea. It is a bounded 2D adaptation, not its non-rigid 3D reconstruction method.
No camera, real observation, test RGB, or Gaussian initialization is modified.
"""
import cv2
import numpy as np

from ..brpo_consistency.geometry import world_points, project, sample_depth, relative_depth_error


DEFAULTS = dict(version=1, alignment=True, grid_size=8, irls_iterations=4,
    match_radius_px256=12., support_radius_px256=2., max_warp_px256=3.,
    minimum_matches=80, minimum_cells=8, validation_stride=5,
    minimum_validation_improvement=.05, minimum_initial_error_px256=.5,
    huber_px256=1.5, smoothness=.1, identity_regularization=.02,
    secondary_max_weight=.25, rgb_agreement_scale=.05, minimum_rgb_advantage=.002,
    validation_photometric_slack=.001)


def basis(xy, width, height, grid_size):
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    coordinates = xy / np.asarray([width-1, height-1]) * (grid_size-1)
    coordinates = np.clip(coordinates, 0, grid_size-1)
    low = np.minimum(np.floor(coordinates).astype(int), grid_size-2)
    delta = coordinates-low
    result = np.zeros((len(xy), grid_size**2))
    rows = np.arange(len(xy))
    for dx, dy in ((0,0),(1,0),(0,1),(1,1)):
        weight = (delta[:,0] if dx else 1-delta[:,0])*(delta[:,1] if dy else 1-delta[:,1])
        result[rows, (low[:,1]+dy)*grid_size+low[:,0]+dx] += weight
    return result


def smoothness_matrix(grid_size):
    pairs = []
    for y in range(grid_size):
        for x in range(grid_size):
            for dx,dy in ((1,0),(0,1)):
                if x+dx < grid_size and y+dy < grid_size:
                    pairs.append((y*grid_size+x,(y+dy)*grid_size+x+dx))
    result = np.zeros((len(pairs), grid_size**2))
    for row,(a,b) in enumerate(pairs):
        result[row,a]=1;result[row,b]=-1
    return result


def dense_flow(nodes, width, height):
    """Corner-aligned bilinear field, consistent with basis() at integer centers."""
    g = nodes.shape[0]
    x = np.linspace(0,g-1,width);y=np.linspace(0,g-1,height)
    ix=np.minimum(x.astype(int),g-2);iy=np.minimum(y.astype(int),g-2)
    dx=(x-ix)[None,:,None];dy=(y-iy)[:,None,None]
    a=nodes[iy[:,None],ix[None,:]];b=nodes[iy[:,None],ix[None,:]+1]
    c=nodes[iy[:,None]+1,ix[None,:]];d=nodes[iy[:,None]+1,ix[None,:]+1]
    return ((1-dy)*((1-dx)*a+dx*b)+dy*((1-dx)*c+dx*d)).astype(np.float32)


def reference_geometry(query, matched, view, reference, target_depth, reference_depth, visible, options):
    h,w = target_depth.shape
    scale=max(w,h)/256
    query=np.asarray(query,dtype=np.float64).reshape(-1,2)
    matched=np.asarray(matched,dtype=np.float64).reshape(-1,2)
    if len(query)!=len(matched):
        raise ValueError('Correspondence arrays differ')
    z, valid = sample_depth(reference_depth, matched)
    expected, expected_z = project(view, world_points(reference, matched, z))
    sampled, valid_target = sample_depth(target_depth, expected)
    valid &= valid_target & (expected_z>1e-8) & np.isfinite(query).all(1) & np.isfinite(expected).all(1)
    valid &= (query[:,0]>=0)&(query[:,0]<=w-1)&(query[:,1]>=0)&(query[:,1]<=h-1)
    valid &= relative_depth_error(expected_z,sampled)<=.15
    displacement=np.linalg.norm(query-expected,axis=1)
    valid &= displacement <= options['match_radius_px256']*scale
    index=np.rint(np.clip(np.nan_to_num(expected),[0,0],[w-1,h-1])).astype(int)
    valid &= visible[index[:,1],index[:,0]]
    return expected, valid


def fit_warp(query, expected, valid, width, height, options):
    g=options['grid_size'];scale=max(width,height)/256
    nodes=np.zeros((g,g,2),dtype=np.float64)
    indices=np.flatnonzero(valid)
    meta=dict(accepted=False,reason='insufficient_reference_evidence',matches=int(len(indices)),
        validation_source='held-out real-reference correspondences; no test RGB',
        heldout_matches=0,initial_median_px256=None,corrected_median_px256=None)
    if not options['alignment']:
        meta['reason']='alignment_disabled';return nodes,meta
    if len(indices)<options['minimum_matches']:
        return nodes,meta
    e=np.asarray(expected)[indices];q=np.asarray(query)[indices]
    cells=np.minimum((e/[width,height]*g).astype(int),g-1)
    if len(np.unique(cells[:,1]*g+cells[:,0]))<options['minimum_cells']:
        meta['reason']='insufficient_spatial_coverage';return nodes,meta
    # Deterministic 80/20 split, independent of RGB and reconstruction metrics.
    validation=np.arange(len(indices))%options['validation_stride']==0
    meta['heldout_matches']=int(validation.sum())
    a=basis(e,width,height,g);target=(q-e)/scale
    initial=float(np.median(np.linalg.norm(target[validation],axis=1)))
    meta['initial_median_px256']=initial
    if initial<options['minimum_initial_error_px256']:
        meta['reason']='already_aligned';return nodes,meta
    train=~validation;a_train=a[train];b_train=target[train]
    smooth=smoothness_matrix(g)
    regularizer=options['smoothness']*(smooth.T@smooth)/len(smooth)+options['identity_regularization']*np.eye(g*g)/(g*g)
    weights=np.ones(train.sum());solution=np.zeros((g*g,2))
    for _ in range(options['irls_iterations']):
        mass=max(weights.sum(),1.)
        matrix=(a_train.T*weights)@a_train/mass+regularizer
        rhs=(a_train.T*weights)@b_train/mass
        solution=np.linalg.solve(matrix,rhs)
        residual=np.linalg.norm(a_train@solution-b_train,axis=1)
        weights=np.minimum(1.,options['huber_px256']/np.maximum(residual,1e-8))
    # Unobserved control nodes remain identity rather than extrapolating an
    # unconstrained warp into holes or the image border.
    solution*=np.clip(a_train.sum(0)/8.,0,1)[:,None]
    maximum=float(np.linalg.norm(solution,axis=1).max())
    if maximum>options['max_warp_px256']:
        solution*=options['max_warp_px256']/maximum
    corrected=float(np.median(np.linalg.norm(a[validation]@solution-target[validation],axis=1)))
    meta['corrected_median_px256']=corrected
    if corrected>initial*(1-options['minimum_validation_improvement']):
        meta['reason']='heldout_geometry_not_improved';return nodes,meta
    meta.update(accepted=True,reason='heldout_geometry_improved',maximum_node_displacement_px256=float(np.linalg.norm(solution,axis=1).max()))
    return solution.reshape(g,g,2)*scale,meta


def remap_rgb(image, flow):
    h,w=image.shape[:2];y,x=np.indices((h,w),dtype=np.float32)
    return cv2.remap(np.asarray(image,dtype=np.float32),x+flow[...,0],y+flow[...,1],
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def supported_pixels(query, expected, valid, nodes, width, height, options):
    scale=max(width,height)/256
    flow_at_points=basis(np.nan_to_num(expected),width,height,nodes.shape[0])@nodes.reshape(-1,2)
    error=np.linalg.norm(expected+flow_at_points-query,axis=1)
    accepted=valid & (error<=3*scale)
    support=np.zeros((height,width),dtype=np.uint8)
    for x,y in np.rint(expected[accepted]).astype(int):
        if 0<=x<width and 0<=y<height:
            cv2.circle(support,(int(x),int(y)),max(1,round(options['support_radius_px256']*scale)),1,-1)
    return support.astype(bool)


def warped_reference(view, reference, target_depth, real_rgb, score):
    h,w=target_depth.shape;y,x=np.indices((h,w))
    points=world_points(view,np.column_stack([x.ravel(),y.ravel()]),target_depth.ravel())
    xy,_=project(reference,points);xy=xy.reshape(h,w,2).astype(np.float32)
    value=cv2.remap(np.asarray(real_rgb,dtype=np.float32),xy[...,0],xy[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return value,np.asarray(score,dtype=np.float32)


def proxy_error(rgb, references, scores):
    total=np.zeros(rgb.shape[:2],dtype=np.float32);mass=np.zeros_like(total)
    for image,score in zip(references,scores):
        total+=np.abs(rgb-image).mean(-1)*score;mass+=score
    numerator=cv2.GaussianBlur(total,(5,5),1.)
    denominator=cv2.GaussianBlur(mass,(5,5),1.)
    return numerator/np.maximum(denominator,1e-8),denominator>1e-8


def correct_and_fuse(candidates, matches, view, references, depths, target_depth, scores, visibility, real_rgb, options):
    h,w=target_depth.shape
    warped,scores_rgb=zip(*(warped_reference(view,r,target_depth,rgb,s) for r,rgb,s in zip(references,real_rgb,scores)))
    corrected=[];supports=[];metadata=[];flows=[]
    for branch,(candidate,pair,reference,depth,visible) in enumerate(zip(candidates,matches,references,depths,visibility)):
        query,matched=pair
        expected,valid=reference_geometry(query,matched,view,reference,target_depth,depth,visible,options)
        nodes,meta=fit_warp(query,expected,valid,w,h,options)
        flow=dense_flow(nodes,w,h)
        aligned=remap_rgb(candidate,flow) if meta['accepted'] else candidate.copy()
        before_error,known=proxy_error(candidate,warped,scores_rgb)
        after_error,_=proxy_error(aligned,warped,scores_rgb)
        # Validate photometry on the same held-out correspondence locations.
        ids=np.flatnonzero(valid)[::options['validation_stride']]
        sites=np.rint(expected[ids]).astype(int)
        if meta['accepted'] and len(sites):
            a=float(np.mean(before_error[sites[:,1],sites[:,0]]));b=float(np.mean(after_error[sites[:,1],sites[:,0]]))
            meta.update(photometric_before=a,photometric_after=b)
            if b>a+options['validation_photometric_slack']:
                meta.update(accepted=False,reason='heldout_reference_photometry_worsened')
                nodes=np.zeros_like(nodes);flow=np.zeros_like(flow);aligned=candidate.copy()
        support=supported_pixels(query,expected,valid,nodes,w,h,options)&visible
        corrected.append(aligned);supports.append(support);flows.append(flow);metadata.append(meta)
    first_error,known=proxy_error(corrected[0],warped,scores_rgb)
    second_error,_=proxy_error(corrected[1],warped,scores_rgb)
    common=supports[0]&supports[1]&visibility[0]&visibility[1]&known
    support_weight=cv2.GaussianBlur(common.astype(np.float32),(5,5),1.)
    disagreement=cv2.GaussianBlur(np.abs(corrected[0]-corrected[1]).mean(-1),(5,5),1.)
    advantage=np.clip((first_error-second_error-options['minimum_rgb_advantage'])/(first_error+second_error+.01),0,1)
    gate=options['secondary_max_weight']*support_weight*advantage*np.exp(-(disagreement/options['rgb_agreement_scale'])**2)
    gate*=visibility[0]&visibility[1]&known
    fused=corrected[0]+gate[...,None]*(corrected[1]-corrected[0])
    fused=np.clip(fused,0,1).astype(np.float32)
    evidence=dict(flow_primary=flows[0],flow_secondary=flows[1],secondary_gate=gate,
        support_primary=supports[0],support_secondary=supports[1],reference_error_primary=first_error,
        reference_error_secondary=second_error)
    summary=dict(branches=metadata,secondary_mean_weight=float(gate.mean()),
        secondary_used_fraction=float((gate>1e-6).mean()),full_image_supervision=True,
        test_rgb_used=False,alignment_kind='bounded smooth 2D observation warp; Video-to-World-inspired, not a 3D non-rigid reproduction')
    return fused,evidence,summary

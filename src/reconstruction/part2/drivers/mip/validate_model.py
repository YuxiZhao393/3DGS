from pathlib import Path
import json,numpy as np
from plyfile import PlyData
def validate_model(folder):
 folder=Path(folder);v=PlyData.read(folder/'hierarchy.ply')['vertex'];bad={}
 required=['x','y','z','opacity']+[f'f_dc_{i}' for i in range(3)]+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
 assert len(v)>0 and all(k in v.data.dtype.names for k in required),'Incomplete Gaussian schema'
 for name in v.data.dtype.names:
  a=v[name]
  if a.dtype.kind=='f' and not np.isfinite(a).all():bad[name]=int((~np.isfinite(a)).sum())
 if bad:raise RuntimeError('Invalid saved Gaussian model '+str(folder)+': '+json.dumps(bad))
 scales=np.exp(np.stack([v[f'scale_{i}'] for i in range(3)],axis=1))
 assert np.isfinite(scales).all() and (scales>0).all(),'Invalid activated Gaussian scales'
 q=np.stack([v[f'rot_{i}'] for i in range(4)],axis=1)
 assert (np.linalg.norm(q.astype(float),axis=1)>1e-10).all(),'Degenerate Gaussian quaternion'
 m=json.loads((folder/'metadata.json').read_text())
 for k in m['keyframes']:
  rt=np.asarray(k['Rt']);assert rt.shape==(4,4) and np.isfinite(rt).all() and np.allclose(rt[3],[0,0,0,1])
  assert np.allclose(rt[:3,:3].T@rt[:3,:3],np.eye(3),atol=1e-4) and np.linalg.det(rt[:3,:3])>0
  assert 'colour_corr' in k and np.asarray(k['colour_corr']).shape==(3,4) and np.isfinite(k['colour_corr']).all()
 aspect=scales.max(axis=1)/scales.min(axis=1)
 result={'scale_aspect_ratio_max':float(aspect.max()),'scale_aspect_ratio_p99':float(np.quantile(aspect,.99)),'scale_aspect_ratio_above_10000_count':int((aspect>10000).sum()),'shape_note':'Shape statistics are diagnostic, not proof of geometric correctness; no parameter clamping or deletion.','passed':True,'vertices':len(v),'floating_attributes_checked':sum(v.data.dtype[n].kind=='f' for n in v.data.dtype.names),'camera_count':len(m['keyframes']),'colour_correction_present':True}
 (folder/'parameter_integrity.json').write_text(json.dumps(result,indent=2));return result

from pathlib import Path
import json,torch
from scene.scene_model import SceneModel
@torch.no_grad()
def check_roundtrip(scene,folder):
 folder=Path(folder)
 indices=sorted(set([0,len(scene.keyframes)//2,len(scene.keyframes)-1]));live=[]
 for i in indices:
  k=scene.keyframes[i];scene.hierarchy.update_cut_for_test(k.get_centre(),scene.render_tau)
  live.append(scene.render_from_id(i)['render'].detach().clone())
 if scene.hierarchy.update_thread is not None:scene.hierarchy.update_thread.join()
 restored=SceneModel.from_scene(str(folder),scene.args);rows=[]
 for i,im in zip(indices,live):
  k=restored.keyframes[i];restored.hierarchy.update_cut_for_test(k.get_centre(),restored.render_tau)
  other=restored.render_from_id(i)['render'];err=(im-other).abs()
  assert torch.allclose(scene.keyframes[i].colour_corr,k.colour_corr,atol=1e-7,rtol=0),'Colour correction did not roundtrip'
  row={'name':k.info['name'],'mean_pixel_error':float(err.mean()),'max_pixel_error':float(err.max())};rows.append(row)
  if row['mean_pixel_error']>.002:raise RuntimeError('Saved model rendering mismatch: '+json.dumps(row))
 (folder/'roundtrip_check.json').write_text(json.dumps({'passed':True,'checks':rows},indent=2))
 del restored;torch.cuda.empty_cache()

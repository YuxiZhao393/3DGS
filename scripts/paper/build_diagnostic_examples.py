#!/usr/bin/env python3
"""Expose rendering differences with reproducible selection, shared crops and scales."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[2]
METHODS=['COLMAP','VGGT','Omega']

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    examples=json.loads((ROOT/'assets/examples/selection_manifest.json').read_text())
    manifest=[]
    for scene in ['Waymo-405841','DL3DV-2','Re10k-1']:
        subset=[r for r in examples if r['dataset']==scene]
        candidates=[]
        for name in sorted({r['frame'] for r in subset}):
            selected=[next(r for r in subset if r['frame']==name and r['method']==m) for m in METHODS]
            paths=[ROOT/r['path'] for r in selected]
            gt_path=paths[0].parent.parent/'GT.png'
            images=[np.asarray(Image.open(p).convert('RGB'),dtype=float)/255 for p in [gt_path]+paths]
            gt=images[0];h,w=gt.shape[:2];side=max(16,round(min(w,h)*.3))
            error=[np.abs(x-gt).mean(2) for x in images[1:]]
            gap=error[1]-error[0]
            for y in np.linspace(round(.02*h),h-side-round(.02*h),13).astype(int):
                for x in np.linspace(round(.02*w),w-side-round(.02*w),13).astype(int):
                    score=float(gap[y:y+side,x:x+side].mean())
                    candidates.append((score,name,x,y,side,images,selected,error))
        score,name,x,y,side,images,selected,error=max(candidates,key=lambda item:item[:4])
        fig,axes=plt.subplots(3,4,figsize=(12,8.2),gridspec_kw={'height_ratios':[1,1,1]})
        for j,(image,label) in enumerate(zip(images,['Reference RGB']+METHODS)):
            axes[0,j].imshow(image);axes[0,j].add_patch(Rectangle((x,y),side,side,fill=False,edgecolor='#ffcf35',lw=1.6))
            axes[0,j].set_title(label,weight='bold');axes[0,j].axis('off')
            axes[1,j].imshow(image[y:y+side,x:x+side],interpolation='nearest')
            axes[1,j].set_title('Identical marked crop');axes[1,j].axis('off')
        axes[2,0].axis('off')
        axes[2,0].text(.03,.85,'Absolute RGB error vs reference\n\nSame scale for every method\n0.00 → 0.20 (values above clip)\n\nNative estimated test cameras\nCamera + appearance errors',va='top',fontsize=9,linespacing=1.5)
        for j,e in enumerate(error,1):
            heat=axes[2,j].imshow(e,cmap='magma',vmin=0,vmax=.2)
            axes[2,j].add_patch(Rectangle((x,y),side,side,fill=False,edgecolor='#35d0bc',lw=1.2))
            axes[2,j].set_title(METHODS[j-1]+' absolute error');axes[2,j].axis('off')
        fig.suptitle(scene+' · '+name+' · fixed 45k endpoint · diagnostic selected view',fontsize=11,weight='bold')
        fig.subplots_adjust(left=.02,right=.93,bottom=.07,top=.94,wspace=.08,hspace=.25)
        bar=fig.colorbar(heat,cax=fig.add_axes([.95,.09,.012,.21]));bar.set_label('Mean |RGB − reference|')
        output=ROOT/'assets/comparisons/part1'/('diagnostic_'+scene)
        for ext in ['png','pdf','svg']:fig.savefig(str(output)+'.'+ext,dpi=220,bbox_inches='tight')
        plt.close(fig)
        manifest.append(dict(scene=scene,frame=name,selection='Among the three committed first/middle/last test identities, maximize mean VGGT-minus-COLMAP absolute RGB error over a fixed square window and 13x13 grid. Diagnostic illustration, not representative average.',
            candidate_frames=sorted({r['frame'] for r in subset}),crop_xywh=[int(x),int(y),side,side],crop_error_gap=score,
            error_map='Per-pixel mean absolute RGB difference on [0,1], shared magma scale [0,.2] for all methods, clipping above .2.',
            source_images=selected,checkpoint_step=45000,camera_protocol='Each method uses its own native estimated test camera; differences combine pose and appearance.'))
    # Preserve the first already-published fixed-test example and its original crop.
    image=Image.open(ROOT/'assets/comparisons/part2/Re10k-1_comparison.png')
    image.crop((0,0,image.width,image.height//3)).save(ROOT/'assets/comparisons/part2/Re10k-1_coverage_failure.png')
    (ROOT/'assets/examples/diagnostic_selection.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'diagnostic_panels':3,'part2_first_test_example':'Re10k 00008.png','selections':[{k:r[k] for k in ['scene','frame','crop_xywh','crop_error_gap']} for r in manifest]},indent=2))

if __name__=='__main__':main()

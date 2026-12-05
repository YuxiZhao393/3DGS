#!/usr/bin/env python3
"""Rebuild paper figures from committed tables and selected RGB evidence (CPU)."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
COLORS={'COLMAP':'#3477a6','VGGT':'#dd8b28','Omega':'#34977a','Full':'#3477a6','Sparse':'#dd8b28',
        'Real-only':'#7f8996','GeoQuery':'#3477a6','BRPO-aligned':'#b65b7b'}
SCENES=['DL3DV-2','Re10k-1','Waymo-405841']
METHODS=['COLMAP','VGGT','Omega']
MIP=['bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titleweight':'bold','axes.labelcolor':'#263348','text.color':'#172840','axes.edgecolor':'#ccd1d8',
 'grid.color':'#e9edf1','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def rows(path):return list(csv.DictReader((ROOT/path).open()))
def save(fig,name):
 p=ROOT/'assets/comparisons'/name;p.parent.mkdir(parents=True,exist_ok=True)
 for ext in ['png','pdf','svg']:fig.savefig(str(p)+'.'+ext,dpi=220,bbox_inches='tight')
 plt.close(fig)
def grid(ax):ax.grid(axis='y',zorder=0);ax.set_axisbelow(True)

def pipeline():
 fig,ax=plt.subplots(figsize=(12,3.0));ax.set_xlim(0,12);ax.set_ylim(0,3);ax.axis('off')
 boxes=[(.1,1.1,3.55,1.55,'PART 1 · DENSE INITIALIZATION','COLMAP / VGGT / VGGT-Ω\nPose + geometry → fixed-pose 3DGS\nRuntime · ATE · convergence · rendering','#edf4fa'),
 (4.2,1.1,3.55,1.55,'PART 2 · UNPOSED SPARSE INPUT','Official native i3dgs\nFull sequence vs fixed sparse sequence\nPose coverage · novel-view quality','#edf7f2'),
 (8.3,1.1,3.55,1.55,'PART 3 · GENERATIVE LOOP','i3dgs → gsplat → GeoQuery\nSelect → restore → optimize (6 rounds)\nDual-reference consistency / Agentic','#faf1f4')]
 for x,y,w,h,title,body,color in boxes:
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.08',facecolor=color,edgecolor='#d3dce5'))
  ax.text(x+.15,y+h-.3,title,fontsize=10,weight='bold');ax.text(x+.15,y+h-.65,body,fontsize=9,va='top',linespacing=1.7)
 for start,end in [(3.72,4.12),(7.82,8.22)]:ax.annotate('',xy=(end,1.86),xytext=(start,1.86),arrowprops={'arrowstyle':'->','lw':1.5,'color':'#62778b'})
 ax.text(.1,.55,'Evaluation: fixed image identities; camera protocol and timing boundaries reported separately.',fontsize=10)
 ax.text(.1,.18,'Observed outcomes: faster neural initialization · sparse-view degradation · modest generative gains; Agentic quality pending.',fontsize=9,color='#5c6878')
 save(fig,'overview/pipeline')

def part1():
 data=rows('results/tables/part1/part1_latest_36.csv')
 fig,axes=plt.subplots(1,3,figsize=(12,3.1))
 for ax,cohort,scenes in [(axes[0],'course',SCENES),(axes[1],'mipnerf360',MIP)]:
  for j,m in enumerate(METHODS):
   selected=[next(r for r in data if r['cohort']==cohort and r['dataset']==s and r['method']==m) for s in scenes]
   ax.bar(np.arange(len(scenes))+(j-1)*.24,[float(r['PSNR']) for r in selected],.24,label=m,color=COLORS[m])
  ax.set_xticks(range(len(scenes)),[s.replace('-405841','') for s in scenes],rotation=40 if len(scenes)>3 else 0,ha='right' if len(scenes)>3 else 'center')
  ax.set_ylabel('PSNR (dB) ↑');ax.set_title('Course scenes · 45k' if cohort=='course' else 'Mip-NeRF 360 · 30k');grid(ax)
 for m in METHODS:
  selected=[r for r in data if r['cohort']=='mipnerf360' and r['method']==m]
  axes[2].scatter([float(r['initialization_seconds']) for r in selected],[float(r['PSNR']) for r in selected],label=m,color=COLORS[m],alpha=.8,s=28)
 axes[2].set(xscale='log',xlabel='Initialization time (s; log scale)',ylabel='Native-camera PSNR (dB) ↑',title='Mip-NeRF 360: speed / quality');axes[2].grid(alpha=.6)
 axes[0].legend(frameon=False,ncol=3,fontsize=8,loc='lower left');fig.tight_layout();save(fig,'part1/quality_runtime')
 convergence=rows('results/tables/part1/part1_course_convergence.csv');loss=rows('results/tables/part1/training_loss.csv')
 fig,axes=plt.subplots(2,3,figsize=(11.5,5.7))
 for j,s in enumerate(SCENES):
  for m in METHODS:
   v=[r for r in convergence if r['dataset']==s and r['method']==m and r['split']=='test'];v.sort(key=lambda r:int(r['iteration']))
   axes[0,j].plot([int(r['iteration'])/1000 for r in v],[float(r['PSNR']) for r in v],label=m,c=COLORS[m],lw=1.4)
   v=[r for r in loss if r['dataset']==s and r['method']==m];v.sort(key=lambda r:int(r['iteration']))
   # Trailing-window mean of logged training loss; raw samples remain in CSV.
   y=np.array([float(r['loss']) for r in v]);smooth=np.array([y[max(0,k-9):k+1].mean() for k in range(len(y))])
   axes[1,j].plot([int(r['iteration'])/1000 for r in v],smooth,label=m,c=COLORS[m],lw=1.2)
  axes[0,j].set(title=s,xlabel='Iteration (×1,000)',ylabel='Online test PSNR (dB) ↑')
  axes[1,j].set(xlabel='Iteration (×1,000)',ylabel='Training loss (10-sample mean)',yscale='log')
  for ax in axes[:,j]:grid(ax)
 axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'part1/convergence_and_loss')
 trajectories=json.loads((ROOT/'results/tables/part1/trajectories.json').read_text())
 fig,axes=plt.subplots(2,3,figsize=(11,6))
 for j,s in enumerate(SCENES):
  subset=[r for r in trajectories if r['dataset']==s];ref=np.array(subset[0]['reference']);axes[0,j].plot(ref[:,0],ref[:,2],c='#222e3e',lw=2,label='Reference')
  for r in subset:
   p=np.array(r['aligned']);axes[0,j].plot(p[:,0],p[:,2],c=COLORS[r['method']],lw=1,label=r['method'])
   axes[1,j].plot(range(len(r['ate'])),r['ate'],c=COLORS[r['method']],lw=1,label=r['method'])
  axes[0,j].set(title=s,xlabel='X',ylabel='Z');axes[0,j].axis('equal')
  axes[1,j].set(xlabel='Registered frame index',ylabel='Aligned position error (m)' if s.startswith('Waymo') else 'Aligned error (reference units)')
  for ax in axes[:,j]:grid(ax)
 axes[0,0].legend(frameon=False,fontsize=7);fig.tight_layout();save(fig,'part1/trajectories_and_errors')
 examples=json.loads((ROOT/'assets/examples/selection_manifest.json').read_text())
 for s in SCENES:
  subset=[r for r in examples if r['dataset']==s];names=sorted({r['frame'] for r in subset});name=names[len(names)//2]
  items=[next(r for r in subset if r['frame']==name and r['method']==m) for m in METHODS]
  paths=[ROOT/items[0]['path']];paths=[paths[0].parent.parent/'GT.png']+[ROOT/r['path'] for r in items]
  fig,axes=plt.subplots(2,4,figsize=(11.5,5.1))
  for k,(path,title) in enumerate(zip(paths,['Reference RGB']+METHODS)):
   image=Image.open(path).convert('RGB');w,h=image.size
   axes[0,k].imshow(image);axes[0,k].set_title(title);axes[0,k].axis('off')
   # Identical central 30% region in every image; never method-specific crops.
   crop=image.crop((int(.35*w),int(.35*h),int(.65*w),int(.65*h)))
   axes[1,k].imshow(crop);axes[1,k].set_title('Same central 30% crop',fontsize=8);axes[1,k].axis('off')
  fig.suptitle(s+' · '+name+' · 45k · native estimated test cameras',fontsize=10)
  fig.tight_layout();save(fig,'part1/examples_'+s)

def part2():
 data=rows('results/tables/part2/part2_latest_24.csv')
 fig,axes=plt.subplots(1,3,figsize=(12,3.4))
 for ax,cohort,scenes in [(axes[0],'course',SCENES),(axes[1],'mipnerf360',MIP)]:
  for j,setting in enumerate(['full','sparse']):
   v=[next(r for r in data if r['cohort']==cohort and r['dataset']==s and r['setting']==setting) for s in scenes]
   ax.bar(np.arange(len(scenes))+(j-.5)*.35,[float(r['PSNR']) for r in v],.35,color=COLORS[setting.title()],label=setting.title())
  ax.set_xticks(range(len(scenes)),[s.replace('-405841','') for s in scenes],rotation=40 if len(scenes)>3 else 0,ha='right' if len(scenes)>3 else 'center')
  ax.set(title='Course scenes' if cohort=='course' else 'Mip-NeRF 360',ylabel='Common-reference PSNR (dB) ↑');grid(ax)
 for setting in ['full','sparse']:
  v=[next(r for r in data if r['cohort']=='course' and r['dataset']==s and r['setting']==setting) for s in SCENES]
  j=0 if setting=='full' else 1
  axes[2].bar(np.arange(3)+(j-.5)*.35,[float(r['keyframes'])/float(r['input_frames'])*100 for r in v],.35,color=COLORS[setting.title()],label=setting.title())
 axes[2].set(xticks=range(3),xticklabels=['DL3DV','Re10k','Waymo'],ylabel='Retained keyframes / input (%)',title='Pose coverage is part of the result');grid(axes[2]);axes[0].legend(frameon=False,ncol=2,fontsize=8)
 fig.tight_layout();save(fig,'part2/quality_and_registration')

def part3():
 data=rows('results/tables/part3/all_stage_metrics.csv')
 def series(scene,arm,control=False):
  return sorted([r for r in data if r['dataset']==scene and r['arm']==arm and (r['stage'].startswith('control_R') if control else r['stage'].startswith('R')) and int(r['step'])<=14000],key=lambda r:int(r['step']))
 fig,axes=plt.subplots(3,3,figsize=(11.5,8.0))
 for j,s in enumerate(SCENES):
  for name,arm,ctrl in [('Real-only','diffusion',True),('GeoQuery','diffusion',False),('BRPO-aligned','brpo_aligned6',False)]:
   v=series(s,arm,ctrl)
   if ctrl:v=series(s,arm,False)[:1]+v
   for k,metric in enumerate(['PSNR','SSIM','LPIPS']):
    axes[k,j].plot([int(r['step'])/1000 for r in v],[float(r[metric]) for r in v],c=COLORS[name],label=name,lw=1.5,marker='o',ms=3)
    axes[k,j].set(xlabel='Cumulative iteration (×1,000)',ylabel=metric+(' ↓' if metric=='LPIPS' else ' ↑'));grid(axes[k,j])
  axes[0,j].set_title(s)
 axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'part3/six_round_metrics')
 # Paired per-view differences show both successes and failures, not only means.
 fig,axes=plt.subplots(1,3,figsize=(11.5,3.1))
 for ax,s in zip(axes,SCENES):
  v=rows('results/tables/part3/'+s+'_paired_test_PSNR.csv');delta=np.sort([float(r['delta_PSNR']) for r in v])
  ax.bar(range(len(delta)),delta,color=['#34977a' if x>=0 else '#b65b7b' for x in delta],width=.85)
  ax.axhline(0,c='#59687a',lw=.7);ax.set(title=s,xlabel='Test views sorted by paired difference',ylabel='BRPO − GeoQuery PSNR (dB)');grid(ax)
 fig.tight_layout();save(fig,'part3/paired_view_deltas')
 runtime=rows('results/tables/part3/runtime.csv')
 fig,ax=plt.subplots(figsize=(8,3.1));labels=[];gen=[];opt=[]
 for s in SCENES:
  for arm in ['diffusion','brpo_aligned6']:
   r=next(r for r in runtime if r['dataset']==s and r['arm']==arm)
   labels.append(s.replace('-405841','')+'\n'+('GeoQuery' if arm=='diffusion' else 'BRPO-aligned'));gen.append(float(r['generation_seconds']));opt.append(float(r['optimization_seconds']))
 ax.bar(range(6),gen,color='#b65b7b',label='Generation / consistency / model setup')
 ax.bar(range(6),opt,bottom=gen,color='#3477a6',label='Gaussian optimization')
 ax.set(xticks=range(6),xticklabels=labels,ylabel='Recorded time (s)',title='R0 → 14k · excludes initialization, warmup and evaluation');grid(ax);ax.legend(frameon=False,fontsize=8)
 fig.tight_layout();save(fig,'part3/recorded_runtime')

def main():
 pipeline();part1();part2();part3()
 from build_diagnostic_examples import main as diagnostic_examples
 diagnostic_examples()
 print('Paper figures regenerated from committed evidence.')

if __name__=='__main__':main()

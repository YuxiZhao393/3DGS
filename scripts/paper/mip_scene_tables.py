"""Mip-NeRF 360 tables: nine individual scenes, never a cross-scene average."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCENES=('bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill')

def read(part,name):
    return list(csv.DictReader((ROOT/'results/tables'/part/name).open()))

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                     ['|'+'|'.join(row)+'|' for row in rows])+'\n'

def triplets(rows,precision=(2,3,3)):
    values=[[] for _ in rows]
    for key,digits,up in zip(('PSNR','SSIM','LPIPS'),precision,(True,True,False)):
        available=[float(row[key]) for row in rows if row is not None]
        best=(max if up else min)(available) if available else None
        for i,row in enumerate(rows):
            if row is None:continue
            text=f'{float(row[key]):.{digits}f}'
            if len(available)>1 and text==f'{best:.{digits}f}':text='**'+text+'**'
            values[i].append(text)
    return [' / '.join(row) if row else 'Pending' for row in values]

def part1():
    data=read('part1','part1_latest_36.csv');rows=[]
    for scene in SCENES:
        selected=[next(r for r in data if r['cohort']=='mipnerf360' and r['dataset']==scene and r['method']==method)
                  for method in ('COLMAP','VGGT','Omega')]
        rows.append([scene]+triplets(selected))
    return table(['Scene','COLMAP','VGGT','VGGT-Ω'],rows)

def part2():
    data=read('part2','part2_latest_24.csv');rows=[]
    for scene in SCENES:
        selected=[next(r for r in data if r['cohort']=='mipnerf360' and r['dataset']==scene and r['setting']==setting)
                  for setting in ('full','sparse')]
        quality=triplets(selected);fastest=min(float(r['reconstruction_seconds']) for r in selected)
        for row,metrics in zip(selected,quality):
            time=f"{float(row['reconstruction_seconds']):.1f}"
            if time==f'{fastest:.1f}':time='**'+time+'**'
            rows.append([scene,row['setting'].title(),metrics,row['keyframes']+'/'+row['input_frames'],time])
    return table(['Scene','Input','PSNR ↑ / SSIM ↑ / LPIPS ↓','Keyframes / input','Time (s) ↓'],rows)

def part3():
    data=read('part3','all_stage_metrics.csv');rows=[]
    for scene in SCENES:
        selected=[next((r for r in data if r['dataset']==scene and r['arm']==arm and r['stage']==stage),None)
                  for arm,stage in (('diffusion','control_R6'),('diffusion','R6'),('brpo_aligned6','R6'))]
        rows.append([scene]+triplets(selected,(4,4,4)))
    return table(['Scene','Real-only 14k','GeoQuery 14k','BRPO-aligned 14k'],rows)

if __name__=='__main__':
    for label,build in [('Part 1',part1),('Part 2',part2),('Part 3',part3)]:
        print(label+' — each metric triplet is PSNR / SSIM / LPIPS\n\n'+build())

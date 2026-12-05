"""Prepare per-run links/copies; source datasets, environments and models stay read-only."""
import json,shutil
from pathlib import Path
from .paths import PROJECT,get,read
from .execution import link,write,sha

def prepare_context(paths,output,part,cohort,dataset,backend,backend_profile=None):
    context=Path(output)/'_context';context.mkdir(parents=True,exist_ok=False)
    if cohort=='mipnerf360':
        link(Path(get(paths,'data.mip_prepared'))/dataset,context/'data'/dataset)
        reference=Path(get(paths,'data.mip_reference'))/(dataset+'.json')
        if reference.exists():
            value=read(reference)
            for old,new in paths.get('reference_prefix_map',{}).items():
                if str(value.get('source','')).startswith(old):value['source']=str(value['source']).replace(old,str(Path(new).expanduser().resolve()),1)
            write(context/'reference'/(dataset+'.json'),value)
        for component in ['part1','part2']:
            profile='mip_tau2' if component=='part1' and backend_profile=='mip_neural' else 'mip'
            link(PROJECT/'src/reconstruction'/component/'drivers'/profile,context/component/'src')
        link(backend,context/('part1/gs' if part=='part1' else 'part2/i3dgs'))
        common=PROJECT/'src/reconstruction'/part/'drivers'/('mip_tau2_common' if part=='part1' and backend_profile=='mip_neural' else 'mip_common')
        link(common,context/'common')
    elif part=='part2':
        link(Path(get(paths,'data.course_prepared'))/dataset,context/'data'/dataset)
        link(backend,context/'i3dgs')
    if part=='part2':
        for prefix in ('weights','part2/weights'):
            link(get(paths,'weights.i3dgs_da3'),context/prefix/'da3-base')
            link(get(paths,'weights.i3dgs_da2'),context/prefix/'da2-small/depth_anything_v2_vits.pth')
    # Existing evaluation code checks source identity; write an explicit current-source receipt.
    relative={}
    for top in ['part1/src','part2/src','common']:
        d=context/top
        if d.exists():
            for p in d.glob('*.py'):relative[str(p.relative_to(context))]=sha(p)
    write(context/'reports/code_sha256.json',relative)
    absolute={str((context/name).resolve()):value for name,value in relative.items()}
    write(Path(output)/'manifests/source_sha256.json',absolute)
    write(context/'runtime_paths.json',{'part':part,'cohort':cohort,'dataset':dataset,'backend':str(backend),'source_receipt':'reports/code_sha256.json','meaning':'New portable packaging receipt; not a claim of a historical GPU validation.'})
    return context

"""Group-constrained planning around the unchanged single-reference generator."""
import copy
from pathlib import Path
import time
from unittest.mock import patch

from ... import pipeline
from ...protocol import read_json,write_json,sha256
from ..cover_planning.pool import digest,selected_views
from ..cover_planning.upstream import COMMIT
from .policy import build_pool,history_rows,rank


def generate(original,scene,manifest,cfg,prepared,output,round_index,checkpoint,
             view_plan=None,previous_views=None,*,options):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    earlier=[read_json(output.parent/f'round_{i}/selected_views.json')['views'] for i in range(1,round_index)]
    history=history_rows(manifest['cameras'],earlier,options)
    candidates,fixed=build_pool(manifest['cameras'],view_plan,round_index,options,cfg['official_shift_distance'])
    started=time.perf_counter()
    indices,diagnostics=rank(scene,history,candidates,manifest['width'],manifest['height'],options,round_index,fixed)
    seconds=time.perf_counter()-started
    chosen=selected_views(candidates,indices,round_index)
    if [v['target_index'] for v in chosen]!=[candidates[i]['target_index'] for i in fixed]:
        raise ValueError('One candidate per ordered target required')
    record=dict(version=2,upstream_commit=COMMIT,options=options,round=round_index,
        parent_sha256=sha256(checkpoint),history=history,history_sha256=digest(history),
        candidates=candidates,candidates_sha256=digest(candidates),selected_indices=indices,
        generation_seeds=[cfg['seed']+10000*round_index+i for i in indices],
        scoring_seconds=seconds,diagnostics=diagnostics,test_rgb_used=False)
    def select(*args,**kwargs):
        write_json(output/'planning.json',record)
        return copy.deepcopy(chosen),dict(policy='cover_pool',mode=options['mode'],
            upstream_commit=COMMIT,selected=len(indices),candidates=len(candidates),
            selection_constraint='one_per_target',history_policy=options['history'],
            planning_sha256=sha256(output/'planning.json'),history_sha256=digest(history),
            score_order='official ascending k=1 within each target, stable ties',test_rgb_used=False)
    base=cfg['seed']+10000*round_index;original_seed=pipeline.seed_all
    def candidate_seed(value):
        slot=value-base
        if not 0<=slot<len(indices):raise ValueError('Unexpected diffusion seed call')
        original_seed(base+indices[slot])
    with patch.object(pipeline,'select_official_views',select),patch.object(pipeline,'seed_all',candidate_seed):
        generated,stats=original(scene,manifest,cfg,prepared,output,round_index,checkpoint,
            view_plan=view_plan,previous_views=previous_views)
    stats.update(planning_seconds=seconds,planning_candidates=len(candidates),planner='grouped_'+options['mode'],
        coverage_history=options['history'],selected_target_count=len(chosen))
    return generated,stats

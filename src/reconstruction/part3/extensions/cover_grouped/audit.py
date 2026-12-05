"""Reuse full v1 integrity and GPU score replay with explicit v2 policies."""
from pathlib import Path
from unittest.mock import patch

from ... import artifacts
from ...protocol import read_json,write_json
from ..cover_planning import audit as original
from ..cover_planning.pool import digest
from .policy import validate_options,build_pool,history_rows,rank,indices_from_scores


def audit(run,replay_scores=False):
    run=Path(run)
    identity=read_json(run/'planning_config.json');options=identity['options'];validate_options(options)
    prepared=Path(read_json(run/'provenance.json')['prepared']);receipt=read_json(prepared/'cpu_preflight.json')
    cfg=read_json(run/'config.json')
    if (identity['source_sha256']!=receipt['cover_grouped_source_sha256']
        or identity['config_sha256']!=receipt['config_sha256'] or options!=receipt['cover_grouped']
        or identity['base_config_sha256']!=digest(cfg) or digest(cfg)!=receipt['base_config_sha256']):
        raise ValueError('Grouped run identity differs from frozen CPU preparation')
    for index in range(1,cfg['rounds']+1):
        record=read_json(run/f'round_{index}/planning.json')
        selection=read_json(run/f'round_{index}/selected_views.json')['selection']
        if record['version']!=2 or selection.get('selection_constraint')!='one_per_target' or selection.get('history_policy')!=options['history']:
            raise ValueError('Missing group/history identity')
    def history(cameras,previous):return history_rows(cameras,previous,options)
    with patch.object(original,'validate_options',validate_options),patch.object(original,'build_pool',build_pool),\
         patch.object(original,'history_rows',history),patch.object(original,'rank',rank),\
         patch.object(original,'indices_from_scores',indices_from_scores):
        expected=original.audit(run,replay_scores)
    for index,views in expected.items():
        plan=read_json(run/'view_targets.json')
        if [v['target_index'] for v in views]!=list(range(len(plan['targets']))):
            raise ValueError('Target set is incomplete or duplicated')
    result=read_json(run/'planning_audit.json')
    result.update(selection_constraint='one_per_target',history_policy=options['history'],
        unchanged_single_reference_training=True)
    write_json(run/'planning_audit.json',result)
    return expected


def evaluate(run,replay_scores=False):
    from ...evaluate import evaluate as base_evaluate
    expected=audit(run,replay_scores)
    def selection(cameras,plan,index,previous_views=None,distance=.5):return expected[index],dict(policy='cover_pool')
    with patch.object(artifacts,'select_official_views',selection):return base_evaluate(run)

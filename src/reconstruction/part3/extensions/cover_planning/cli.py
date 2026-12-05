"""Opt-in COVER planning; frozen baseline runners are unchanged."""
import argparse
from pathlib import Path
from unittest.mock import patch

from ... import pipeline
from ...protocol import ROOT, read_json, write_json, sha256, clear_proxies, load_config
from .pool import validate_options
from .upstream import verify_source
from .generation import generate


def run(config, prepared, output, r0):
    cfg = load_config(config)
    options = cfg.pop('cover_planning')
    validate_options(options)
    receipt = read_json(Path(prepared)/'cpu_preflight.json')
    upstream = verify_source()
    source = {str(p.relative_to(ROOT)): sha256(p) for p in Path(__file__).parent.glob('*.py')}
    if receipt.get('cover_planning') != options or receipt['config_sha256'] != sha256(config):
        raise ValueError('CPU-prepared planning configuration changed')
    if receipt.get('cover_source_sha256') != source or receipt.get('cover_upstream') != upstream:
        raise ValueError('Planning implementation changed after CPU preparation')
    if cfg['pseudo_supervision'] != 'whole_image' or 'consistency_fusion' in cfg or 'brpo_refinement' in cfg:
        raise ValueError('COVER v1 requires the unmodified single-reference full-image baseline')
    original = pipeline.generate
    def wrapper(*args, **kwargs):
        identity = Path(output)/'planning_config.json'
        if not identity.exists():
            write_json(identity, dict(options=options, upstream=upstream, source_sha256=source,
                config_sha256=sha256(config), test_rgb_used=False, protocol='COVER on synthetic GeoQuery observations; not NBV-Gym benchmark reproduction'))
        return generate(original, *args, **kwargs, options=options)
    with patch.object(pipeline, 'generate', wrapper):
        return pipeline.run(cfg, prepared, output, r0)


def main():
    clear_proxies()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    for key in ('config', 'prepared', 'output', 'r0-from-run'):
        r.add_argument('--'+key, type=Path, required=True)
    e = sub.add_parser('evaluate');e.add_argument('--run', type=Path, required=True)
    e.add_argument('--replay-scores', action='store_true', help='Re-render scores from every parent checkpoint before test evaluation')
    args = parser.parse_args()
    if args.command == 'run':
        run(args.config, args.prepared, args.output, args.r0_from_run)
    else:
        from .audit import evaluate
        evaluate(args.run, replay_scores=args.replay_scores)


if __name__ == '__main__':
    main()

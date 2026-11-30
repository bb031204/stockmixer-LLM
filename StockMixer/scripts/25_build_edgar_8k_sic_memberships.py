"""Build an immutable SEC-SIC membership artifact from upstream EDGAR 8-K index observations.

Usage examples:
  python scripts/25_build_edgar_8k_sic_memberships.py --output outputs/artifacts/news/sec_sic_8k/20261125_NASDAQ_bracketed
  python scripts/25_build_edgar_8k_sic_memberships.py --policy pit_locf --max-gap-days 120 --output outputs/artifacts/news/sec_sic_8k/20261125_NASDAQ_pit_locf
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from news_fusion.configuration import load_llm_config, read_yaml
from news_fusion.edgar_8k_sic import DEFAULT_MAX_GAP_DAYS, POLICIES, build_artifact
from news_fusion.industry_dictionary import IndustryDictionary
from news_fusion.outputs import destination
from news_fusion.time_axis import Axis


def resolve(value):
    path = Path(value)
    return (path if path.is_absolute() else PROJECT / path).resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=PROJECT / 'configs/stockmixer.yaml')
    parser.add_argument('--dataset', default=None, choices=('NASDAQ', 'NYSE', 'SP500'))
    parser.add_argument('--filings', type=Path, default=None, help='Path to filings_8k.jsonl or its directory')
    parser.add_argument('--policy', default=None, choices=POLICIES)
    parser.add_argument('--max-gap-days', type=int, default=None)
    parser.add_argument('--output', type=Path, default=None, help='Output directory under outputs/artifacts/news/sec_sic_8k/')
    args = parser.parse_args(argv)

    base_path = args.config if args.config.is_absolute() else PROJECT / args.config
    base = read_yaml(base_path)
    llm_path = Path(base['llm']['config'])
    llm_path = llm_path if llm_path.is_absolute() else base_path.parent / llm_path
    config = load_llm_config(llm_path)

    sic_cfg = config.get('edgar_8k_sic') or {}
    dataset = args.dataset or base['market_name']
    policy = args.policy or sic_cfg.get('policy') or 'bracketed_interpolation'
    max_gap_days = args.max_gap_days
    if max_gap_days is None:
        if args.policy is None and 'max_gap_days' in sic_cfg:
            max_gap_days = sic_cfg['max_gap_days']
        else:
            max_gap_days = DEFAULT_MAX_GAP_DAYS[policy]
    filings = args.filings or sic_cfg.get('source_filings')
    if not filings:
        raise ValueError('Provide --filings or configure edgar_8k_sic.source_filings in configs/llm.yaml')
    if not config.get('industry_dictionary'):
        raise ValueError('industry_dictionary must be configured in configs/llm.yaml')

    axis = Axis.load(resolve(base['data']['axis_dir']) / (dataset + '.json'))
    dictionary = IndustryDictionary(resolve(config['industry_dictionary']['directory']))

    if args.output is not None:
        output = destination(PROJECT, str(args.output))
    else:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output = destination(PROJECT, 'outputs/artifacts/news/sec_sic_8k/%s_%s_%s' % (stamp, dataset, policy))

    manifest = build_artifact(resolve(filings), axis, dictionary, output, policy=policy, max_gap_days=max_gap_days)
    summary = {
        'output': str(output),
        'relative_output': output.relative_to(PROJECT).as_posix(),
        'dataset': manifest['dataset'],
        'policy': manifest['policy'],
        'validity_basis': manifest['validity_basis'],
        'max_gap_days': manifest['max_gap_days'],
        'retrospective_only': manifest['retrospective_only'],
        'source_manifest_matches': manifest['source_manifest_matches'],
        'stats': manifest['stats'],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

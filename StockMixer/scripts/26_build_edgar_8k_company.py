"""Freeze upstream EDGAR 8-K filings into an offline FinBERT-encoded company-channel artifact.

Usage examples:
  python scripts/26_build_edgar_8k_company.py --device cuda --batch-size 64
  python scripts/26_build_edgar_8k_company.py --filings D:/financial_data_project2/data_enriched/edgar_8k/NASDAQ_2013_2017/filings_8k.jsonl --source-only
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from news_fusion.configuration import load_llm_config, read_yaml
from news_fusion.edgar_8k_company import build_source_artifact, encode_company_filings
from news_fusion.encoder import LocalFinBert
from news_fusion.io import digest_file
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
    parser.add_argument('--source-output', type=Path, default=None)
    parser.add_argument('--features-output', type=Path, default=None)
    parser.add_argument('--device', default=None, help='FinBERT encoding device (e.g. cuda or cpu)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--source-only', action='store_true', help='Only freeze source articles/links; skip FinBERT')
    args = parser.parse_args(argv)

    base_path = args.config if args.config.is_absolute() else PROJECT / args.config
    base = read_yaml(base_path)
    llm_path = Path(base['llm']['config'])
    llm_path = llm_path if llm_path.is_absolute() else base_path.parent / llm_path
    config = load_llm_config(llm_path)

    dataset = args.dataset or base['market_name']
    comp_cfg = config.get('edgar_8k_company') or {}
    sic_cfg = config.get('edgar_8k_sic') or {}
    filings = args.filings or comp_cfg.get('source_filings') or sic_cfg.get('source_filings')
    if not filings:
        raise ValueError('Provide --filings or configure edgar_8k_company.source_filings in configs/llm.yaml')

    axis = Axis.load(resolve(base['data']['axis_dir']) / (dataset + '.json'))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    source_out = destination(
        PROJECT,
        str(args.source_output) if args.source_output else f'outputs/artifacts/news/edgar_8k_company/{stamp}_{dataset}_source',
    )
    print(f'[8K-COMPANY] building source artifact from {resolve(filings)}...', flush=True)
    source_manifest = build_source_artifact(resolve(filings), axis, source_out)
    summary = {
        'dataset': dataset,
        'source_output': str(source_out),
        'source_relative': source_out.relative_to(PROJECT).as_posix(),
        'stats': source_manifest['stats'],
        'publication_range': source_manifest['publication_range'],
    }
    if args.source_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    f = config['finbert']
    model_dir = resolve(f['model_dir'] or config['pipeline']['model_directory'])
    installed = json.loads((model_dir / 'download_manifest.json').read_text(encoding='utf-8'))
    for name, sha in installed['files'].items():
        if digest_file(model_dir / name) != sha:
            raise ValueError('Local FinBERT installation changed: ' + name)
    device = args.device or f['device']
    print(f'[8K-COMPANY] encoding {source_manifest["articles"]} filings on device={device} (batch_size={args.batch_size})...', flush=True)
    backend = LocalFinBert(model_dir, device, f['max_length'], installed['model_available_at'])
    features_out = destination(
        PROJECT,
        str(args.features_output) if args.features_output else f'outputs/artifacts/news/edgar_8k_company/{stamp}_{dataset}_features',
    )
    cache_dir = destination(PROJECT, config['pipeline']['cache'], kind='cache')
    feat_manifest = encode_company_filings(
        source_out,
        backend,
        features_out,
        cache_dir,
        batch_size=args.batch_size,
        progress=lambda n, total, counts: print(
            f'[8K-ENCODE] {n}/{total} cache={counts.get("cache_hit", 0)} inferred={counts.get("inferred", 0)}',
            flush=True,
        ),
    )
    summary.update(
        features_output=str(features_out),
        features_relative=features_out.relative_to(PROJECT).as_posix(),
        encoded=feat_manifest['successful'],
        encoding_counts=feat_manifest['counts'],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

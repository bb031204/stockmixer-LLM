"""Build/validate source-backed stock/company display tables, or query an exact dataset ticker."""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from news_fusion.outputs import destination
from news_fusion.security_catalog import build_catalog, load_catalog, lookup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build')
    build.add_argument('--sources', required=True, type=Path)
    build.add_argument('--output', type=Path)
    validate = commands.add_parser('validate')
    validate.add_argument('--catalog', type=Path)
    query = commands.add_parser('lookup')
    query.add_argument('--catalog', type=Path)
    query.add_argument('--dataset', required=True, choices=('NASDAQ', 'NYSE', 'SP500'))
    query.add_argument('--ticker', required=True)
    args = parser.parse_args(argv)
    if args.command == 'build':
        output = destination(PROJECT, args.output, dataset='NASDAQ_NYSE_SP500', kind='security_catalog', category='artifacts/news/security_catalog')
        summary = build_catalog(PROJECT, args.sources, output)
        print(json.dumps({'output': str(output), 'datasets': summary}, ensure_ascii=False, indent=2))
    else:
        catalog = args.catalog
        if catalog is None:
            index = json.loads((PROJECT / 'docs/stock_company_mapping_index.json').read_text(encoding='utf-8'))
            catalog = PROJECT / index['catalog']
        if args.command == 'validate':
            rows, manifest = load_catalog(catalog, PROJECT)
            print(json.dumps({'valid': True, 'stocks': len(rows), 'datasets': manifest['datasets']}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(lookup(catalog, args.dataset, args.ticker, PROJECT), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

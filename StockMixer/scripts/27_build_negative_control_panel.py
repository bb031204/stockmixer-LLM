"""Derive company-channel negative-control panels from a published news panel.

Usage examples:
  python scripts/27_build_negative_control_panel.py --source outputs/artifacts/news/pipelines/<prep>/NASDAQ_panel --kind sentiment_permuted
  python scripts/27_build_negative_control_panel.py --source <panel> --kind stock_permuted --seed 20261128
  python scripts/27_build_negative_control_panel.py --source <panel> --kind date_shifted --shift 31

The derived panel goes to outputs/artifacts/news/negative_controls/<timestamp>_<dataset>_<kind>
and is used by pointing llm.yaml `panels.<dataset>` at it; training code is unchanged.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from news_fusion.dataset import NewsPanel
from news_fusion.negative_control import CHANNEL, KINDS, SUPPORTED_CHANNELS, build_control_panel
from news_fusion.outputs import destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--kind', choices=KINDS, required=True)
    parser.add_argument('--channel', choices=SUPPORTED_CHANNELS, default=CHANNEL)
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--shift', type=int, default=31, help='date_shifted only: sessions to move news later')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)
    source = args.source if args.source.is_absolute() else PROJECT / args.source
    dataset = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))['dataset']
    suffix = args.kind if args.channel == CHANNEL else f'{args.channel}_{args.kind}'
    output = destination(PROJECT, args.output, dataset=dataset, kind=suffix, category='artifacts/news/negative_controls')
    path, params = build_control_panel(source, output, args.kind, seed=args.seed, shift_sessions=args.shift, channel=args.channel)
    NewsPanel(path)  # full hash/shape/zero-fill verification through the training loader
    shown = {k: v for k, v in params.items() if k != 'permutation'}
    print(json.dumps(shown, ensure_ascii=False, indent=2))
    print('[FILE] negative-control panel=' + str(path))


if __name__ == '__main__':
    main()

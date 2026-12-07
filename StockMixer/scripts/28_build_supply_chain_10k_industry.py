"""Build a verified NewsPanel with causal SEC 10-K directed supply-chain industry features.

Usage example:
  python scripts/28_build_supply_chain_10k_industry.py \
      --base-panel outputs/artifacts/news/pipelines/<prep>/NASDAQ_panel \
      --edges D:/financial_data_project2/data_enriched/supply_chain_10k/NASDAQ_2012_2017/supply_chain_edges.jsonl \
      --market-dirs outputs/artifacts/market_original/NASDAQ outputs/artifacts/market_original/SP500 outputs/artifacts/market_original/NYSE

Keeps `company` and `market` tensors bit-for-bit identical to `--base-panel` and verifies the
published artifact via `NewsPanel` before exiting.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from news_fusion.dataset import NewsPanel
from news_fusion.outputs import destination
from news_fusion.supply_chain_10k_industry import build_supply_chain_10k_industry_panel


def _resolve(path):
    return path if path.is_absolute() else PROJECT / path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-panel", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--market-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--edge-ttl", type=int, default=380)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    base_panel = _resolve(args.base_panel)
    edges = _resolve(args.edges)
    market_dirs = [_resolve(p) for p in args.market_dirs]
    dataset = json.loads((base_panel / "manifest.json").read_text(encoding="utf-8"))["dataset"]
    output = destination(
        PROJECT,
        args.output,
        dataset=dataset,
        kind="supply_chain_10k_industry",
        category="artifacts/news/panels_supply_chain_10k",
    )
    manifest = build_supply_chain_10k_industry_panel(
        base_panel_dir=base_panel,
        supply_chain_edges_path=edges,
        market_dirs=market_dirs,
        output_dir=output,
        edge_ttl=args.edge_ttl,
        project=PROJECT,
    )
    NewsPanel(output)  # full SHA256 / shape / zero-fill verification through the training loader
    print(json.dumps(manifest["supply_chain_10k_industry"], ensure_ascii=False, indent=2))
    print(json.dumps(manifest["coverage"]["industry"], ensure_ascii=False, indent=2))
    print("[FILE] supply_chain_10k_industry panel=" + str(output))


if __name__ == "__main__":
    main()

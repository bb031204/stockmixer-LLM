"""Compare negative-control runs with the reference run and E0.

python configs/negative_controls/compare.py  ->  prints a table and writes compare.csv next to this file.
Columns: best epoch by val_loss; Val/Test IC, RIC at that epoch; news-subset mse_diff (val and test);
and the mean over the last 10 epochs (robust to the near-flat val_loss selection).
"""
import csv
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / 'outputs'
RUNS = [('reference', next((p.name for p in sorted(OUT.glob('20261129_015506_NASDAQ_fusion*'))), None))] + [
    (name, next((p.name for p in sorted(OUT.glob('*_NASDAQ_fusion_c_nc_' + name))), None))
    for name in ('sentperm', 'stockperm', 'dateshift31')]


def row(label, directory):
    h = json.loads((OUT / directory / 'tables/history.json').read_text(encoding='utf-8'))
    best = min(h, key=lambda e: (e['val_loss'], e['epoch']))
    t = json.loads((OUT / directory / 'tables/test_metrics.json').read_text(encoding='utf-8'))
    cell = t['news_subset']['channels']['company']['cell']
    tail = h[-10:]
    mean = lambda key: sum(e[key] for e in tail) / len(tail)
    return {'run': label, 'dir': directory, 'epochs': len(h), 'best_epoch': best['epoch'],
            'val_ic': best['val_ic'], 'val_ric': best['val_ric'], 'val_news_mse_diff': best['val_news_mse_diff'],
            'test_ic': t['IC'], 'test_ric': t['RIC'], 'test_p10': t['prec_10'], 'test_sr5': t['sharpe5'],
            'test_news_mse_diff': cell['mse_diff'], 'test_ci95_low': cell['mse_diff_ci95']['low'],
            'test_ci95_high': cell['mse_diff_ci95']['high'],
            'test_dir_acc': cell['direction_acc_final'], 'base_dir_acc': cell['direction_acc_base'],
            'last10_val_ic': mean('val_ic'), 'last10_val_ric': mean('val_ric'),
            'last10_test_ic': mean('test_ic'), 'last10_test_ric': mean('test_ric'),
            'last10_val_news_mse_diff': mean('val_news_mse_diff')}


def main():
    e0 = json.loads((OUT / '20261116_132645_NASDAQ_E0/tables/test_metrics.json').read_text(encoding='utf-8'))
    print('E0 test: IC %.5f RIC %.4f P@10 %.4f SR5 %.3f' % (e0['IC'], e0['RIC'], e0['prec_10'], e0['sharpe5']))
    rows = []
    for label, directory in RUNS:
        if directory is None or not (OUT / directory / 'tables/test_metrics.json').exists():
            print('%-10s not finished' % label)
            continue
        rows.append(row(label, directory))
    for r in rows:
        print('%-10s ep%2d | val IC %.4f RIC %.4f mse_diff %+.2e | test IC %.5f RIC %.4f P@10 %.4f SR5 %.3f '
              'mse_diff %+.2e [%+.2e,%+.2e] dir %.4f/%.4f | last10 valIC %.4f testIC %.5f' % (
                  r['run'], r['best_epoch'], r['val_ic'], r['val_ric'], r['val_news_mse_diff'], r['test_ic'],
                  r['test_ric'], r['test_p10'], r['test_sr5'], r['test_news_mse_diff'], r['test_ci95_low'],
                  r['test_ci95_high'], r['test_dir_acc'], r['base_dir_acc'], r['last10_val_ic'], r['last10_test_ic']))
    if rows:
        with (Path(__file__).parent / 'compare.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()

#!/usr/bin/env bash
# 依次运行三组 company 通道负对照（参考运行：outputs/20261129_015506_NASDAQ_fusion，同种子同配置）。
# 先等待参考运行结束，避免与之争用 GPU。
set -u
cd "$(dirname "$0")/../.."
PY=/c/Users/marti/anaconda3/envs/stockmixer/python.exe
REF=outputs/20261129_015506_NASDAQ_fusion/_artifact/run_status.json
while grep -q '"in_progress"' "$REF" 2>/dev/null; do sleep 30; done
echo "[NC] reference finished: $(cat "$REF" | tr -d '\n')"
for name in sentperm stockperm dateshift31; do
  echo "[NC] $(date '+%F %T') start $name"
  "$PY" src/train_strict.py --config configs/negative_controls/stockmixer_nc_${name}.yaml \
    > "configs/negative_controls/nc_${name}.console.log" 2>&1
  echo "[NC] $(date '+%F %T') end $name exit=$?"
done

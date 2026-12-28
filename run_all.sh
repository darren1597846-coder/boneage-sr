#!/usr/bin/env bash
# 一次跑完整個實驗。用法：
#   bash run_all.sh /path/to/test_images "/path/to/Bone age ground truth.xlsx"
#   bash run_all.sh --smoke        # 用合成影像 + dummy 模型測試流程（不需網路取得骨齡模型）
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--smoke" ]]; then
  python scripts/00_download_weights.py
  python tests/make_synthetic.py --n 6 --out tests/synthetic
  python scripts/01_prepare_testset.py --images-dir tests/synthetic/images \
      --labels tests/synthetic/labels.csv --out tests/synthetic/test.csv
  python scripts/02_make_groups.py --test tests/synthetic/test.csv --work tests/work --no-crop
  python scripts/03_predict.py --backend dummy --test tests/synthetic/test.csv --work tests/work
  python scripts/04_evaluate.py --work tests/work --out tests/results
  python scripts/05_visualize.py --work tests/work --out tests/results/cases --worst 2
  echo "smoke test 完成：tests/results/report.md"
  exit 0
fi

IMAGES="$1"; LABELS="$2"
python scripts/00_download_weights.py
python scripts/01_prepare_testset.py --images-dir "$IMAGES" --labels "$LABELS" --out data/test.csv
python scripts/02_make_groups.py --test data/test.csv --work work
python scripts/03_predict.py --test data/test.csv --work work
python scripts/04_evaluate.py --work work --out results
python scripts/05_visualize.py --work work --out results/cases --worst 5
echo "完成：results/report.md"

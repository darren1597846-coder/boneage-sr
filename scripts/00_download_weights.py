"""下載 Real-ESRGAN / RealESRNet 官方權重到 weights/ 並驗證 sha256。

用法：python scripts/00_download_weights.py [--dir weights]
骨齡模型與裁切模型不需手動下載：第一次執行 02/03 時由 Hugging Face 依 config.json
中鎖定的 revision 自動下載並快取。
"""

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bsr.common import sha256  # noqa: E402
from bsr.sr import SR_MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="weights")
    args = ap.parse_args()
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for key, info in SR_MODELS.items():
        if info["url"] is None:  # 自行微調的權重，不從網路下載
            continue
        path = out / info["file"]
        if not path.is_file():
            print(f"下載 {key} ...")
            urllib.request.urlretrieve(info["url"], path)
        digest = sha256(path)
        status = "OK" if digest == info["sha256"] else "不符！請刪除後重新下載"
        print(f"{info['file']}: sha256 {status}")


if __name__ == "__main__":
    main()

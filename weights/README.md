# 權重

權重檔不放在 GitHub（`.pth` 已列入 `.gitignore`）。

| 檔案 | 來源 | 取得方式 |
|---|---|---|
| `RealESRGAN_x4plus.pth`、`RealESRGAN_x2plus.pth`、`RealESRNet_x4plus.pth` | Real-ESRGAN 官方 | `python scripts/00_download_weights.py`（自動下載並驗證 sha256） |
| `RSNA_ESRNet_x4_ft.pth`（67 MB） | 本研究以 RSNA X 光微調 | 下載連結：（(https://drive.google.com/file/d/1FjcDGla8ZzBcR7wDiOHiLYMehUtgrrJD/view?usp=sharing)）；或執行 `python scripts/06_finetune_sr.py` 重新產生（T4 約 20 分鐘） |

`RSNA_ESRNet_x4_ft.json` 是本研究那次微調的紀錄：fold 3–4 的 2,000 張訓練、100 張驗證，3,000 步，L1 損失；驗證集 PSNR（128→512）由 33.24 dB 提升到 36.31 dB（Bicubic 為 32.47 dB）。

骨齡模型與手部裁切模型會在第一次執行時，由 Hugging Face 依設定檔中鎖定的版本自動下載。

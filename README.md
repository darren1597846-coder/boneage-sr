# 低解析度手部 X 光影像修復對骨齡預測的影響

**Effect of Super-Resolution Restoration of Low-Resolution Hand Radiographs on Deep-Learning Bone Age Assessment**

將 RSNA 手部 X 光降低解析度後，以不同方法（不修復、Bicubic、Real-ESRGAN、RealESRNet、以 X 光微調的 RealESRNet）修復，再用同一個固定的骨齡模型預測，比較各方法對骨齡準確度的影響。完整報告見 [`docs/report.pdf`](docs/report.pdf)。

## 主要結果

主實驗：7,557 張，乾淨劣化。MAE 單位為月，括號內為平均偏差，正值代表高估。

| 組別 | 128 像素 MAE（偏差） | 64 像素 MAE（偏差） |
|---|---|---|
| 原圖（512 像素） | 5.94（+0.02） | 5.94（+0.02） |
| 不修復（雙線性） | 6.48（−0.08） | 10.15（−1.43） |
| Bicubic | 6.55（−0.88） | 10.26（−1.82） |
| **X 光微調 SR（本研究）** | **6.49（+0.81）** | **9.25（+4.17）** |
| RealESRNet（官方） | 9.54（+6.91） | 15.41（+6.18） |
| Real-ESRGAN（官方） | 10.73（+8.46） | 19.31（+11.87） |

- 以自然影像訓練的官方 SR 會讓骨齡被系統性高估，5–10 歲最嚴重（Real-ESRGAN 在 128 像素時 +14.7 個月）。個案放大圖顯示 SR 把生長板縫隙畫成細線、把腕骨畫成緊貼的大塊。
- 同一個網路改用 RSNA X 光以 L1 損失微調後，高估幾乎消失：128 像素時與不修復相當（p = 0.75），64 像素時比不修復準 0.90 個月（p < 10⁻⁷）。
- 加入雜訊與 JPEG 的嚴重劣化下，模型會大幅低估骨齡（64 像素 MAE 36 個月），此時所有 SR 都顯著較好，X 光微調 SR 最佳（17.3 個月）。
- PSNR 較高不代表骨齡較準：128 像素時官方 RealESRNet 的 PSNR 比不修復高 1.8 dB，MAE 卻多了 3.1 個月。

各組完整數字、成對統計檢定、年齡分層與圖表在 [`results/`](results/)。

## 方法概要

![MAE vs resolution](results/main_7557/figures/mae_vs_resolution.png)

1. **資料**：RSNA Pediatric Bone Age（Kaggle `kmader/rsna-bone-age`）。
2. **避免資料洩漏**：骨齡模型 [`ianpan/bone-age`](https://huggingface.co/ianpan/bone-age) 是 3 個子模型的平均，合起來看過全部訓練影像。因此只評估作者 fold 清單中的 fold 0–2，每張影像只交給訓練時沒看過它的子模型（out-of-fold）。SR 微調只用 fold 3–4。
3. **劣化**：裁切手部後，以 INTER_AREA 縮到最長邊 256／128／64 像素；真實劣化版本再加高斯雜訊（σ = 2）與 JPEG（品質 75）。
4. **修復**：放大回 512 像素，所有組別尺寸、直方圖匹配、性別資訊完全相同。
5. **評估**：MAE、RMSE、平均偏差、各年齡層偏差；PSNR／SSIM 另外呈現。成對比較使用配對 bootstrap 95% CI 與 Wilcoxon 檢定，並以 Holm 法校正。

## 專案結構

```
bsr/                  共用模組：影像讀寫、劣化、SR 推論、骨齡模型包裝
scripts/
  00_download_weights.py   下載 Real-ESRGAN 官方權重並驗證 sha256
  01_prepare_testset.py    建立評估清單＋資料洩漏檢查（--oof 為 out-of-fold 模式）
  02_make_groups.py        裁切、劣化、各方法修復，產生所有組別影像
  03_predict.py            骨齡推論（依 fold 使用對應子模型）
  04_evaluate.py           指標、統計檢定、年齡分層、作圖、report.md
  05_visualize.py          個案放大比較圖
  06_finetune_sr.py        以 RSNA X 光微調 RealESRNet（L1、無 GAN）
  run_chunked.py           分批執行一整輪實驗，可中斷後接續
  make_cases.py            分批執行後產生個案圖
config_clean_ft.json  主實驗設定（乾淨劣化）
config_realistic.json 真實劣化設定（雜訊＋JPEG）
data/rsna_trainval_splits_ianpan.csv  模型作者的 fold 清單（用於洩漏控制）
results/              三次實驗的結果摘要、統計、圖表、個案圖
docs/report.pdf       完整實驗報告
docs/design_notes.md  資源盤點與設計說明
tests/make_synthetic.py  產生合成影像，供不需 GPU 的流程測試
```

## 如何執行

需求：Python 3.11–3.12、NVIDIA GPU（顯存 ≥ 6 GB）。RTX 3080 Ti 上主實驗約 93 分鐘、真實劣化約 42 分鐘。

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS／Linux：source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.47.1 timm==1.0.12 albumentations==1.4.24 spandrel==0.4.1 "huggingface-hub>=0.26,<1" "numpy<2" pandas scikit-image opencv-python-headless scipy scikit-learn matplotlib openpyxl

# 1. 下載 RSNA 資料（Kaggle）後，建立評估清單
python scripts/01_prepare_testset.py --oof --images-dir <影像資料夾> --labels <boneage-training-dataset.csv> --out data/test_full.csv
python scripts/01_prepare_testset.py --oof --sample 1000 --images-dir <影像資料夾> --labels <boneage-training-dataset.csv> --out data/test_3000.csv

# 2. 權重：官方 SR 權重＋X 光微調權重（見 weights/README.md）
python scripts/00_download_weights.py
python scripts/06_finetune_sr.py --images-dir <影像資料夾> --exclude data/test_full.csv data/test_3000.csv

# 3. 兩輪實驗（可中斷，重跑同一行會接續）
python scripts/run_chunked.py --name clean --config config_clean_ft.json --test data/test_full.csv --drive store --device cuda
python scripts/run_chunked.py --name real  --config config_realistic.json --test data/test_3000.csv --drive store --device cuda

# 4. 個案圖
python scripts/make_cases.py --name clean --config config_clean_ft.json --test data/test_full.csv --store store --device cuda
```

Windows 的逐步說明見 [`LOCAL_WINDOWS.md`](LOCAL_WINDOWS.md)，Google Colab 版本見 [`run_colab_optional.ipynb`](run_colab_optional.ipynb)。沒有 GPU 時可先跑流程測試：`bash run_all.sh --smoke`（合成影像＋假模型，數字無意義）。

## 資料與授權

- RSNA 影像未包含在本儲存庫，請自行從 Kaggle 下載並遵守其使用條款。
- 骨齡模型 `ianpan/bone-age`、`ianpan/bone-age-crop`：Apache-2.0，僅供研究，未經臨床核准。
- fold 清單取自 [`i-pan/bone-age-prediction`](https://github.com/i-pan/bone-age-prediction)（MIT, © 2025 Ian Pan）。
- Real-ESRGAN／RealESRNet 權重：[`xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN)（BSD-3-Clause）。

## 參考文獻

1. Santomartino SM, et al. Evaluating the Robustness of a Deep Learning Bone Age Algorithm to Clinical Image Variation Using Computational Stress Testing. *Radiology: Artificial Intelligence* 2024;6(3):e230240.
2. Wang X, et al. Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data. ICCVW 2021. arXiv:2107.10833.
3. Halabi SS, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology* 2019;290(2):498–503.

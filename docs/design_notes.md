# 低解析度手部 X 光 × 影像修復 × 骨齡預測

本專案把組員的「初步研究架構」做成可以執行的實驗程式，並先完成資源盤點。
標記說明：✅ 已實際查核／測試｜⚠ 有條件可用｜❓ **待確認**（未驗證，請勿當成事實寫進報告）

查核日期：2026-12-12。

---

## 1. 資源盤點

| 資源 | 狀態 | 實際情況 | 本專案怎麼用 |
|---|---|---|---|
| Kaggle `kmader/rsna-bone-age` | ⚠ | 頁面存在，內容是 2017 RSNA Pediatric Bone Age Challenge 的手部 X 光。檔案結構、test 標籤是否附在裡面 ❓（Kaggle 頁面要登入且以 JS 載入，無法在此查到） | 取得影像。**評估必須用挑戰賽的 200 張 test set**（見第 2 節） |
| `ianpan/bone-age`（HF） | ✅ | 3-fold ConvNeXtV2-Tiny ensemble，Apache-2.0。輸入灰階 + 性別（`female`: 1=女），輸出骨齡（月）。作者報告 200 張 test set MAE 4.16 月（含裁切 + 直方圖匹配）。訓練資料是挑戰賽 **全部 14,036 張** training+validation | **主要骨齡模型**，固定權重、鎖定 revision `2ab81275…` |
| `ianpan/bone-age-crop`（HF） | ✅ | MobileNetV3 手部框偵測，Apache-2.0，輸出 xywh | 在原始 HR 影像上算一次裁切框，所有組別共用 |
| `i-pan/bone-age-prediction`（GitHub） | ✅ | 上面 HF 模型的官方訓練／推論程式，MIT。鎖定套件版本（torch 2.6.0、transformers 4.47.1、timm 1.0.12、albumentations 1.4.24），提供 14,036 張的 fold 清單 `data/splits.csv` | 推論流程照它實作；fold 清單用於**資料洩漏檢查**（已附在 `data/`） |
| `i-pan/boneage`（GitHub，原架構方案 A） | ❌ 不建議 | 只有 2 次 commit，README 寫「setup 與執行說明之後補上」，看不到權重下載位置，沒有 LICENSE | 不使用。方案 B（上面的 HF 模型）是同作者較新、完整、可重現的版本 |
| `sm-santomartino/boneAgeFiles` | ✅ 用途已查明 | 是 Santomartino 等人（*Radiology: AI* 2024, doi:10.1148/ryai.230240）的論文附件，資料夾含 `RSNA_res32`～`res1024` 等**解析度變換**與亮度、對比、翻轉等壓力測試影像；測的是 2017 冠軍模型（16Bit）。無 LICENSE | **不是程式依賴**，而是最直接的**先行文獻**：他們已證明解析度改變會讓骨齡模型預測不穩定。報告的文獻回顧一定要引用 |
| Real-ESRGAN（GitHub） | ⚠ | BSD-3-Clause；官方權重 x4plus、x2plus、RealESRNet_x4plus 均可下載（已驗證 sha256）。官方套件依賴 basicsr，與新版 torchvision 有已知不相容 | 改用 `spandrel` 直接載入同一份權重（已實測可用），支援灰階（複製成 3 通道） |
| OpenCV / scikit-image / scikit-learn | ✅ | 標準套件 | 劣化、Bicubic、PSNR/SSIM、MAE/RMSE |

## 2. 原架構必須修正的三個地方

**(1) 資料洩漏：不能拿 ensemble 去評估 Kaggle 的訓練影像。**
`ianpan/bone-age` 的 ensemble 合起來看過全部 14,036 張 training+validation 影像。如果像原架構寫的「自己切 train/val/test」再用這個固定 ensemble 評估，test 影像其實是模型的訓練資料，MAE 會被嚴重低估，修復方法之間的差異也不可信。兩種合法做法：

| 模式 | 評估影像 | 模型 | 張數 | 優缺點 |
|---|---|---|---|---|
| **A. Kaggle OOF（建議）** | Kaggle 有標籤的訓練影像中屬於 fold 0/1/2 者 | 每張只交給沒看過它的子模型 `net{fold}` | 約 7,500 張（train 子集），可用 `--sample` 抽樣 | 只需要 Kaggle；樣本多、統計力強。單一子模型的 MAE 會比 ensemble 略高（作者報告 net0 在 test set 約 4.45–4.67 月） |
| B. 挑戰賽 test set | 200 張 test 影像 | 3-fold ensemble | 200 | 最接近作者公布的成績，但 test 標籤需另外取得 ❓ |

OOF 的依據：作者 README 說明 net0/net1/net2 分別由 fold 0/1/2 當保留集訓練，fold 3、4 則三個子模型都用來訓練，所以 fold 3/4 會被自動排除。匯出用的是 `last.ckpt`（固定步數），而不是依 fold 驗證成績挑的 `best.ckpt`，所以保留 fold 也沒有被拿來選模型。
→ `01_prepare_testset.py` 預設（模式 B）會比對作者公開的 14,036 張 ID 清單，有重疊就直接中止；加 `--oof` 則改成只留 fold 0/1/2 並記錄 fold，`03_predict.py` 會自動依 fold 選子模型。
→ 注意：作者的 fold 清單是否和 Kaggle 版的 ID 完全一致 ❓（ID 範圍 1377–15612 吻合；腳本會印出各 fold 實際配對到的張數，請檢查是否約為每 fold 2,500 張）。

**(2) 模型本來就只看 512 px。** 模型的 `preprocess` 會把影像最長邊縮到 512。RSNA 原圖平均約 1675×1324，所以「降到 1024」之類的劣化對模型根本沒有影響。劣化等級必須以**模型輸入 512** 為基準來設計：本專案預設最長邊 256（2×）、128（4×）、64（8×），形成劑量–反應曲線。

**(3)「不修復」組不存在純粹的不修復。** 小圖送進模型一定會被放大到 512，模型內建用的是雙線性。所以 `none` 組定義為「雙線性放大 = 直接把小圖交給模型」，並在報告中明講。

## 3. Real-ESRGAN 適不適合手部 X 光？

結論：**可以當實驗組，但不能當「修復成功」的證據**，而且需要對照組。

- Real-ESRGAN 用自然影像與 GAN + 感知損失訓練，目的是「看起來清晰」，會生成原圖沒有的紋理。有研究在胸部 X 光上就觀察到 Real-ESRGAN 輸出含有不真實的細節（arXiv:2211.00577），也有研究因 GAN 幻覺風險改用 diffusion（arXiv:2512.22209）。
- 骨齡判讀依賴生長板寬度、骨骺形狀與融合程度，正好是 SR 最可能「編造」的高頻結構。本專案冒煙測試也看到：Real-ESRGAN 會把原圖雜訊抹平、邊緣變得過度銳利。
- **本專案加入的關鍵對照：RealESRNet_x4plus。** 它和 Real-ESRGAN 網路結構、訓練劣化完全相同，只差在**沒有 GAN 損失**（只用 L1）。兩者比較就能回答「GAN 生成的細節是幫助還是誤導骨齡模型」。

更適合醫學影像的方向（列為延伸，尚未實作）：
1. **用 RSNA training 影像微調 SR 模型**（對 test set 不構成洩漏，因為 SR 訓練不碰 test 影像）。微調 Real-ESRGAN 在醫學影像已有先例（arXiv:2211.00577）。
2. **PSNR 導向的 SR**（如 SwinIR classical SR、RealESRNet），幻覺較少。
3. **Task-driven SR**：以骨齡損失一起訓練 SR，直接最佳化下游任務。
4. **反向思路**：用低解析度影像微調骨齡模型（但這回答的是「模型能否適應」，跟「修復有沒有用」是不同問題）。

## 4. 視覺品質 ≠ 骨齡準確度

| | 回答的問題 | 角色 |
|---|---|---|
| 骨齡 MAE / RMSE、成對比較 | 修復後模型預測更準嗎？ | **主要結論** |
| 相對 hr 的預測偏移 | 修復讓答案改變多少？（同 Santomartino 的 MAD 概念） | 主要 |
| PSNR / SSIM（參考影像 = 512 px HR） | 修復後和原圖像素有多像？ | 次要，分開呈現 |
| 局部放大個案圖 | SR 有沒有改變生長板、骨骺？ | 定性檢查 |

`04_evaluate.py` 會畫「PSNR vs MAE」散佈圖，就是為了直接檢查兩者是否一致。PSNR 高、MAE 卻變差，就是視覺品質與診斷資訊脫鉤的證據。

## 5. 實驗設計

```
原始 HR ─(在 HR 上裁切一次)─┬─ INTER_AREA → 512 ──────────────────── hr 組（亦為 PSNR/SSIM 參考）
                            └─ INTER_AREA → L ∈ {256,128,64} ─┬─ 雙線性 → 512 ─ lrL_none
                                                              ├─ Bicubic → 512 ─ lrL_bicubic
                                                              ├─ RealESRNet → 512 ─ lrL_realesrnet（L=256 無 x2 權重，跳過）
                                                              └─ Real-ESRGAN → 512 ─ lrL_realesrgan
所有組別：同尺寸 → 同一直方圖匹配 → 同一固定 ensemble 模型 → 同一性別資訊
```

- **固定預訓練模型、不重新訓練**：回答「修復能否讓現成模型在低解析度輸入下恢復準確度」。
- **配對統計**：同 200 張影像跑所有組別，用配對 bootstrap 95% CI + Wilcoxon signed-rank，Holm 校正多重比較。
- 所有參數在 `config.json`，執行時複製一份到 `work/config_used.json`；每張影像的劣化尺寸與 SR 權重記在 `work/groups.csv`；裁切框記在 `work/crop_boxes.csv`。
- 預設劣化為 INTER_AREA（抗鋸齒下採樣）。這是乾淨的「解析度不足」模型，不含雜訊、模糊或 JPEG 壓縮；若要更接近真實，可在 `02_make_groups.py` 加入，但要在報告中說明。

## 6. 執行

### 需求
Python 3.11 或 3.12，建議有 NVIDIA GPU。200 張 × 11 組在 2 核 CPU 上產生 SR 約需 30+ 分鐘，GPU 只要幾分鐘。沒有 GPU 就用 `run_colab.ipynb`。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh --smoke     # 先用合成影像 + dummy 模型確認流程（不需 Hugging Face）
```

### 正式實驗（模式 A：只用 Kaggle，建議）
```bash
kaggle datasets download -d kmader/rsna-bone-age -p rsna --unzip   # 先 ls 確認實際檔名
python scripts/00_download_weights.py
python scripts/01_prepare_testset.py --oof --sample 300 \
       --images-dir rsna/boneage-training-dataset/boneage-training-dataset \
       --labels rsna/boneage-training-dataset.csv --out data/test.csv   # 每 fold 300 張 → 900 張
python scripts/02_make_groups.py
python scripts/03_predict.py          # 自動依 fold 使用 net0/net1/net2
python scripts/04_evaluate.py
python scripts/05_visualize.py --worst 5 --level 128
```
上面的 Kaggle 路徑是依常見結構寫的 ❓，請依實際解壓結果修改。先用 `--sample 300` 跑通，有時間再拿掉跑全部。

### 正式實驗（模式 B：挑戰賽 200 張 test set）
```bash
python scripts/00_download_weights.py                        # Real-ESRGAN 權重 + sha256 驗證
python scripts/01_prepare_testset.py --images-dir <test影像資料夾> \
       --labels "<Bone age ground truth.xlsx>" --out data/test.csv   # 含洩漏檢查
python scripts/02_make_groups.py                             # 裁切、劣化、修復
python scripts/03_predict.py                                 # 骨齡推論（首次會從 HF 下載模型）
python scripts/04_evaluate.py                                # 指標、統計、圖、report.md
python scripts/05_visualize.py --worst 5 --level 128         # 預測偏移最大的個案
```
或一行：`bash run_all.sh <test影像資料夾> "<標籤檔>"`

### 輸出
- `results/report.md`：摘要表與成對比較表，可直接貼進報告
- `results/summary.csv`、`comparisons.csv`、`image_quality_per_image.csv`
- `results/mae_vs_resolution.png`、`psnr_vs_error.png`、`results/cases/case_<pid>.png`

## 6b. 選做實驗（`run_colab_optional.ipynb`）

| 項目 | 做法 | 設定檔 |
|---|---|---|
| 加大樣本 | `--oof --sample 1000`，3 個 fold 共 3,000 張 | — |
| X 光微調 SR | `06_finetune_sr.py`：從 RealESRNet_x4plus 開始，只用 L1 損失；訓練影像取自 fold 3、4（不在評估集），一半訓練對加入隨機雜訊／JPEG | 新方法 `realesrnet_ft` |
| 第一輪 | 乾淨劣化，比較 none／bicubic／realesrnet_ft／realesrnet／realesrgan | `config_clean_ft.json` |
| 第二輪 | 下採樣後加高斯雜訊（σ = 2，0–255 尺度）與 JPEG（品質 75） | `config_realistic.json` |

`04_evaluate.py` 會多輸出 `bias_by_age.csv`（各年齡層平均偏差），成對比較也會多一項「微調 SR 對原版 RealESRNet」。雜訊與 JPEG 的強度是本專案自訂的中等值 ❓，可在設定檔調整。

## 7. 已驗證 / 待確認清單

已在工作環境實際跑過（Python 3.13、CPU、spandrel 0.4.1、opencv 5.0）：權重下載與 sha256、Real-ESRGAN x2/x4 與 RealESRNet x4 灰階推論、分塊推論、所有組別尺寸一致、評估統計與作圖、洩漏檢查（以真實訓練 ID 1377 測試會正確中止）。

❓ 待確認：
1. **`ianpan/bone-age` 實際推論**：此工作環境無法連 Hugging Face，所以 `03_predict.py --backend hf` 沒有實測。程式照作者官方 `inference.py` 寫，第一次在你的機器／Colab 跑時請先用 `--limit 5` 測。
2. Kaggle 資料集的實際檔案結構，以及是否包含 200 張 test set 的骨齡標籤。
3. 200 張 test set 的 ID 與作者 fold 清單確實不重疊（腳本會自動檢查）。
4. requirements.txt 的版本組合在 Python 3.11/3.12 + GPU 上的安裝結果；Colab 只補裝必要套件、沿用內建 torch。
5. 「臨床顯著誤差」門檻預設 12 個月，請和指導老師確認（`config.json` 可改）。
6. `05_visualize.py` 的預設放大區域是大概位置，需依實際裁切後影像調整。

## 8. 授權與使用限制
- `ianpan/bone-age`、`bone-age-crop`：Apache-2.0，作者聲明僅供研究與展示，**未經任何主管機關核准用於臨床**。
- `data/rsna_trainval_splits_ianpan.csv` 取自 `i-pan/bone-age-prediction`（MIT, © 2025 Ian Pan），只含 ID 與 fold，不含影像或標籤。
- Real-ESRGAN 權重：BSD-3-Clause。
- RSNA 影像：依 Kaggle / RSNA 資料使用條款 ❓（請在下載頁確認）。

## 9. 參考文獻
- Santomartino SM, et al. Evaluating the Robustness of a Deep Learning Bone Age Algorithm to Clinical Image Variation Using Computational Stress Testing. *Radiology: Artificial Intelligence* 2024;6(3):e230240.
- Wang X, et al. Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data. ICCVW 2021. arXiv:2107.10833.
- Halabi SS, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology* 2019;290(2):498–503.
- Fine-tuned GAN-based Model for Medical Image Super-Resolution. arXiv:2211.00577.
- Pan I. ianpan/bone-age model card；i-pan/bone-age-prediction（GitHub）.

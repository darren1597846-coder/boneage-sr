# 在自己電腦（Windows + NVIDIA 顯卡）執行選做實驗

以下指令都在「命令提示字元」（cmd）中執行。**路徑不要有中文或空格**（OpenCV 在 Windows 讀不到含中文的路徑），建議放在 `C:\bone\`。

## 1. 安裝 Python 3.12（已安裝可跳過）
到 python.org 下載 Python 3.12，安裝時勾選 **Add python.exe to PATH**。確認：
```
py -3.12 --version
```

## 2. 解壓專案、建立環境
把 `boneage_sr.zip` 解壓到 `C:\bone\`，得到 `C:\bone\boneage_sr\`。
```
cd C:\bone\boneage_sr
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.47.1 timm==1.0.12 albumentations==1.4.24 spandrel==0.4.1 "huggingface-hub>=0.26,<1" "numpy<2" pandas scikit-image opencv-python-headless scipy scikit-learn matplotlib openpyxl
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
最後一行應該印出 `True NVIDIA GeForce RTX 3080 Ti`。若是 `False`，先更新 NVIDIA 驅動程式。
（不要用 `pip install -r requirements.txt`，在 Windows 會裝成沒有 GPU 的 PyTorch。）

## 3. 下載資料
登入 Kaggle，到 https://www.kaggle.com/datasets/kmader/rsna-bone-age 按 **Download**（約 10 GB），解壓到 `C:\bone\rsna\`。
找出兩個路徑（用檔案總管看）：
- 訓練影像資料夾：裡面有一萬多張 `數字.png`，例如 `C:\bone\rsna\boneage-training-dataset\boneage-training-dataset`
- 標籤檔：`boneage-training-dataset.csv`

## 4. 權重
```
python scripts\00_download_weights.py
```
再從 Google Drive 的 `boneage_optional\` 下載 `RSNA_ESRNet_x4_ft.pth` 和 `RSNA_ESRNet_x4_ft.json`，放進 `C:\bone\boneage_sr\weights\`（微調已完成，不用重訓）。

## 5. 建立評估清單（與 Colab 那次完全相同的影像）
把下面的 `<影像資料夾>`、`<標籤檔>` 換成第 3 步找到的路徑：
```
python scripts\01_prepare_testset.py --oof --images-dir <影像資料夾> --labels <標籤檔> --out data\test_full.csv
python scripts\01_prepare_testset.py --oof --sample 1000 --images-dir <影像資料夾> --labels <標籤檔> --out data\test_3000.csv
```
第一個約 7,557 張，第二個 3,000 張。

## 6. 跑兩輪（可中斷，重跑同一行會從沒完成的批次接著跑）
```
python scripts\run_chunked.py --name clean --config config_clean_ft.json --test data\test_full.csv --drive store --device cuda
python scripts\run_chunked.py --name real --config config_realistic.json --test data\test_3000.csv --drive store --device cuda
```
第一次執行會自動從 Hugging Face 下載骨齡模型（約 340 MB）。
結果在 `store\results_clean\` 與 `store\results_real\`，把這兩個資料夾傳給 Claude。

## 7. 個案圖（第一輪完成後）
```
python scripts\make_cases.py --name clean --config config_clean_ft.json --test data\test_full.csv --store store --device cuda
```
圖片在 `store\results_clean\cases_fingers\` 與 `cases_wrist\`。

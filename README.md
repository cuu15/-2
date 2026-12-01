# ECG-AF-Detection

## 專案簡介
本專案為十二導程心電圖（12-lead ECG）心房顫動（Atrial Fibrillation, AF）AI 輔助辨識系統，以 Rot-IIR-SSM 模型進行心電圖訊號分析，並透過圖形化介面呈現預測結果。

## 檔案說明
| 檔案 | 說明 |
|---|---|
| `app_tkinter.py` | 心電圖辨識系統圖形化介面 |
| `demo_20.npz` | 20 筆示範資料 |
| `test_ecg_ids.csv` | ECG 測試資料索引 |

## 注意事項
目前 Repository 僅包含部分程式與示範資料。完整執行仍需搭配模型權重、校正參數及相關 Python 模組。

## 技術
- Python
- Tkinter
- NumPy
- Rot-IIR-SSM
- 12-lead ECG

組員:11224143 蕭悅媗 11222229 蘇家丞
# 基於 YOLOv8 的臉部表情辨識系統 — 情緒偵測

## 一、專案簡介
本專案使用 **YOLOv8** 物件偵測模型結合 **OpenCV**，對圖像、影片與即時視訊串流中的人臉進行表情辨識（包含快樂、悲傷、憤怒、驚訝等常見情緒狀態）。實作流程參考「電腦視覺之家」文章《實戰 | 使用YOLOv8實現臉部表情識別》，透過 Roboflow 進行資料標註，並於 Google Colab 運用 Ultralytics CLI 完成模型訓練與推論部署。

| 項目 | 內容 |
| :--- | :--- |
| **任務** | 臉部表情偵測與多類別情緒分類 |
| **核心方法** | YOLOv8x 物件偵測（搭配 OpenCV Haar Cascade 輔助即時人臉定位） |
| **使用工具** | Python、Ultralytics (`yolov8`)、OpenCV、Google Colab、Roboflow |
| **訓練環境** | Google Colab (GPU 加速) |

## 二、資料集與標註流程
本專案採用包含多種臉部表情的影像資料集，並透過 **Roboflow** 完成資料準備：
1. **影像收集**：彙整涵蓋快樂（Happy）、悲傷（Sad）、憤怒（Angry）、驚訝（Surprise）等情緒狀態的正面與多角度人臉影像。
2. **特徵標註**：於 Roboflow 平台手動框選臉部區域（包含眉毛、眼睛、鼻子與嘴巴等關鍵表情特徵），並賦予對應的情緒標籤。
3. **格式匯出**：將標註完成的資料集匯出為 **YOLOv8 格式**壓縮檔（`yolov8.zip`），系統會自動生成對應的訓練/驗證資料夾與 `data.yaml` 設定檔。

## 三、方法與流程
1. **資料集掛載與解壓**
   * 將匯出的 `yolov8.zip` 上傳至 Google Drive，於 Colab 環境中掛載雲端硬碟並解壓縮至工作目錄。
2. **模型架構與訓練**
   * 採用 Ultralytics 官方提供的超大型預訓練模型 `yolov8x.pt` 進行遷移學習（Transfer Learning），輸入影像解析度統一調整為 `640×640`。
   * 訓練過程中自動記錄各項 Loss 變化與 mAP 指標，並將最佳權重（`best.pt`）儲存至指定的 Google Drive 專案目錄中。
3. **離線影片與即時視訊推論**
   * **影片批次預測**：載入訓練完成的 `best.pt`，設定信心度閾值 `conf=0.55`，對測試影片進行逐幀表情偵測並輸出標註結果影片。
   * **即時串流辨識**：結合 OpenCV 的 **Haar Cascade Classifier** 快速掃描攝影機畫面中的人臉位置，再將偵測區域送入 YOLOv8 模型進行即時情緒狀態預測。

### 訓練參數設定

| 參數項 | 設定值 | 說明 |
| :--- | :--- | :--- |
| `task` | `detect` | 物件偵測任務 |
| `mode` | `train` | 模型訓練模式 |
| `model` | `yolov8x.pt` | 預訓練權重模型 |
| `data` | `/content/data.yaml` | 資料集類別與路徑設定檔 |
| `epochs` | `100` | 總訓練迭代次數 |
| `imgsz` | `640` | 輸入影像尺寸（640×640） |
| `batch` | `8` | 每次迭代的批次大小 |
| `project` | `/content/drive/report` | 訓練結果與權重輸出路徑 |
| `save` | `True` | 自動保存訓練過程與最佳權重 |

## 四、模型評估與實作亮點
* **端到端情緒定位與分類**：有別於傳統兩階段分類器，YOLOv8 能在單次推論中同時完成「人臉邊界框定位」與「情緒類別判斷」，具備高推論速度與多目標同時偵測能力。
* **訓練結果視覺化**：訓練完成後，於輸出目錄（`report/`）自動生成 `results.png`（訓練與驗證損失/準確率曲線）、`confusion_matrix.png`（各情緒類別混淆矩陣）以及 `best.pt` 最佳模型權重。
* **雙模式推論支援**：支援透過 CLI 指令快速對靜態圖片與影片檔進行批次推論，亦可透過 Python + OpenCV 腳本串接本地網路攝影機（Webcam）進行低延遲即時互動辨識。

## 五、與參考文章的優化與差異
| 項目 | 參考文章 | 本專案整理 |
| :--- | :--- | :--- |
| **指令格式修正** | 原文指令存在連寫與缺漏空白（如 `conf=0.55source=`、`drivedrive.mount`） | 修正所有語法與空格錯誤，拆分為可直接複製執行的標準區塊 |
| **即時推論實作** | 原文僅以文字提及 Haar Cascade 結合 YOLOv8 的概念 | 補齊完整的 OpenCV + YOLOv8 即時攝影機推論 Python 腳本 |
| **結構與參數說明** | 參數散落於單行指令中 | 整理為結構化參數對照表與標準 GitHub 專案目錄 |

## 六、執行方式

### 1. 環境安裝
建議於 Google Colab（開啟 GPU 加速）或具備 Python 3.8+ 的本機環境執行，安裝以下必要套件：
```bash
pip install ultralytics opencv-python
```

### 2. Google Colab 模型訓練
將 `yolov8.zip` 上傳至 Google Drive 後，依序執行以下指令：
```python
# 安裝 Ultralytics 套件並掛載 Google Drive
!pip install ultralytics
from google.colab import drive
drive.mount('/content/drive')
```

```bash
# 解壓縮 Roboflow 匯出的資料集
!unzip /content/drive/Face-emotion-detection-YOLO-v8/yolov8.zip -d /content/

# 啟動 YOLOv8 模型訓練
!yolo task=detect mode=train model=yolov8x.pt data=/content/data.yaml epochs=100 imgsz=640 batch=8 project=/content/drive/report save=True
```

### 3. 影片檔推論預測
使用訓練完成的 `best.pt` 權重對指定影片進行情緒偵測（推論結果將自動儲存於 `runs/detect/predict/`）：
```bash
!yolo task=detect mode=predict model=/content/drive/MyDrive/best.pt conf=0.55 source=/content/drive/video save=True
```

### 4. 即時攝影機辨識（OpenCV + YOLOv8）
若需在本機端開啟 Webcam 進行即時表情辨識，可執行 `webcam_detect.py`：
```python
import cv2
from ultralytics import YOLO

# 載入訓練完成的 YOLOv8 權重與 OpenCV 人臉偵測器
model = YOLO("best.pt")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 使用 Haar Cascade 快速定位人臉
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) > 0:
        # 送入 YOLOv8 進行情緒偵測與畫面繪製
        results = model.predict(source=frame, conf=0.55, verbose=False)
        annotated_frame = results[0].plot()
    else:
        annotated_frame = frame

    cv2.imshow("YOLOv8 Facial Emotion Recognition", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

## 七、專案結構
```text
Facial-Emotion-Recognition-YOLOv8/
├── data.yaml                     # Roboflow 匯出的資料集類別與路徑設定檔
├── best.pt                       # 訓練完成之最佳 YOLOv8 模型權重
├── webcam_detect.py              # OpenCV Haar Cascade + YOLOv8 即時攝影機推論程式
├── report/                       # 訓練過程指標圖表（Loss 曲線、混淆矩陣等）
└── README.md                     # 專案說明文件
```

## 八、參考資料
* 電腦視覺之家，《實戰 | 使用YOLOv8實現臉部表情識別》：https://zhuanlan.zhihu.com/p/1927118824295102227
* Ultralytics YOLOv8 官方文件：https://docs.ultralytics.com/
* Roboflow 資料標註平台：https://roboflow.com/
* OpenCV 官方文件：https://docs.opencv.org/

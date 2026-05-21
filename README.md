# 音符识别深度学习项目（Music Note Recognition）

基于深度学习的钢琴音符自动识别系统。项目通过对 `.wav` 音频文件提取两类特征——librosa 声学特征向量与梅尔频谱图——分别训练 DNN 与 CNN 模型，最终实现对 12 种音名（A, A#, B, C, C#, D, D#, E, F, F#, G, G#）的多分类预测。

---

## 一、项目简介

本仓库收录了 Team 3 的深度学习课题：**通过音频文件识别钢琴弹奏的音符**。

- **任务类型**：多分类（12 类音名）
- **输入**：单音钢琴 `.wav` 音频
- **输出**：预测的音符类别（A / A# / B / ... / G#）
- **数据规模**：
  - 原始音频样本：185 个 `.wav` 文件（覆盖 A2–E5 共 37 个音高，每个音高 5 次采样）
  - 数据增强后：370 个 `.wav` 文件
  - 频谱图样本：370 张 `.png` 图像
- **建模思路**：双模型并行对比
  1. **Model 1（DNN）**：基于 librosa 提取的 26 维声学特征（MFCC、chroma、spectral centroid、rolloff、zero crossing rate 等）
  2. **Model 2（CNN）**：基于由 `.wav` 转换得到的梅尔频谱图（spectrogram PNG）

完整建模文档详见仓库根目录下的 `DeepLearning_Whitepaper_Team3.docx` 与 `DeepLearning_Project_Team3.pptx`。

---

## 二、核心功能

### 1. 音频特征提取
- 通过 `librosa` 从 `.wav` 文件批量提取以下声学特征：
  - `chroma_stft`、`rmse`、`spectral_centroid`、`spectral_bandwidth`、`rolloff`、`zero_crossing_rate`
  - 20 维 MFCC 系数（`mfcc1` ~ `mfcc20`）
- 提取结果存入 [datasetEnhanced.csv](datasetEnhanced.csv) / [datasetEnhancedAug.csv](datasetEnhancedAug.csv)

### 2. 频谱图生成
- 使用 `matplotlib.pyplot.specgram` 将每个 `.wav` 文件转换为带 `inferno` 色彩映射的频谱图 `.png`
- 输出目录：[img_data/](img_data/)（共 370 张）

### 3. 数据可视化
- `seaborn` lmplot / boxplot / FacetGrid 多维分析声学特征与音名/八度的关系
- 用于验证不同音符在特征空间中的可分性

### 4. 分层数据集划分
- 通过 `sklearn` 的 `train_test_split(..., stratify=y)` 保持每个音符类别在训练/验证集中的均匀分布
- 训练/验证文件清单分别落盘到 [X_traini.csv](X_traini.csv) 与 [X_testi.csv](X_testi.csv)

### 5. 两种神经网络模型

#### Model 1：Dense Neural Network
- 输入：26 维 librosa 特征（经 `StandardScaler` 标准化）
- 网络结构：`512 → 256 → 128 → 64 → 32 → 12`，每层 ReLU 激活 + Dropout（0.3 ~ 0.6）
- 输出层：softmax × 12
- 损失函数：`sparse_categorical_crossentropy`
- 优化器：Adam（lr=0.001）
- 训练轮次：最多 250 epochs，配合 EarlyStopping（patience=40）

#### Model 2：Convolutional Neural Network
- 输入：频谱图 RGB 图像
- 网络结构：`Conv2D(128) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64) → Dense(32) → Dense(12, softmax)`
- 损失函数：`sparse_categorical_crossentropy`
- 优化器：Adam（lr=0.001）
- 训练轮次：最多 100 epochs，配合 EarlyStopping（patience=30）

### 6. 模型评估
- `classification_report` + `confusion_matrix`
- 训练/验证预测结果分别落盘到 [Model Results/](Model%20Results/) 目录下

---

## 三、安装部署步骤

### 1. 环境要求
- Python 3.8+
- 推荐使用 `venv` 或 `conda` 创建独立环境
- 操作系统：macOS / Linux / Windows 均可
  - 注意：在 [Music_Note_Model.ipynb](Music_Note_Model.ipynb) 的 Cell 4 中已根据 `platform.system()` 自动切换 Windows / Colab 路径

### 2. 安装依赖

本项目尚未提供 `requirements.txt`，可通过以下命令一次性安装：

```bash
pip install numpy pandas scikit-learn matplotlib seaborn \
            tensorflow keras librosa opencv-python pillow scipy jupyter
```

主要依赖说明：

| 库 | 用途 |
| --- | --- |
| `librosa` | 音频加载、特征提取（MFCC / chroma / spectral） |
| `tensorflow` / `keras` | 构建并训练 DNN 与 CNN |
| `scikit-learn` | 标签编码、特征标准化、训练/验证分层划分、评估指标 |
| `matplotlib` / `seaborn` | 频谱图生成与数据可视化 |
| `opencv-python` (`cv2`) | 频谱图像预处理 |
| `pandas` / `numpy` / `scipy` | 数据加载、数组运算 |

### 3. 配置数据路径

打开 [Music_Note_Model.ipynb](Music_Note_Model.ipynb) 中的 **Cell 4**，将 `BASE_PATH` 修改为本机项目根目录：

```python
BASE_PATH = '/Users/minako/Desktop/情报学/就职/衬衫猫/数据分析项目/audiodataanalysis'
```

> 若在 Google Colab 中运行，请改回 `'/content/drive/My Drive/Colab Notebooks/project'` 并取消 Cell 1 中 `drive.mount` 的注释。

### 4. 启动 Notebook

```bash
cd "/Users/minako/Desktop/情报学/就职/衬衫猫/数据分析项目/audiodataanalysis"
jupyter notebook Music_Note_Model.ipynb
```

---

## 四、基本使用示例

### 示例 1：从零开始走完完整流程

按顺序执行 [Music_Note_Model.ipynb](Music_Note_Model.ipynb) 中的全部 Cell 即可：

1. Cell 3 ~ 4：导入依赖 & 配置 `BASE_PATH`
2. Cell 7：将 `All Audio Samples - Augmented/` 内全部 `.wav` 转为频谱图，输出至 `img_data/`
   - ⚠️ 若 `img_data/` 已有图片，请先清空再运行，否则会重复生成
3. Cell 8 ~ 10：构建 [dataset.csv](dataset.csv)（仅文件名列）
4. Cell 27 ~ 29：合并人工标注的 [datasetEnhancedAug.csv](datasetEnhancedAug.csv) 得到带标签的完整数据
5. Cell 33 ~ 41：探索性可视化（特征 vs Note / Octave）
6. Cell 43 ~ 54：训练 **Model 1（DNN）**，模型权重保存到 `Model Results/MusicalNote_Model_wam08002.h5`
7. Cell 56 ~ 67：分层切分 → 将训练/验证图片复制到 `Train/` 与 `Validation/` → 转为 numpy 数组并落盘为 `train_data.npz` / `val_data.npz`
8. Cell 70 ~ 76：训练 **Model 2（CNN）**，模型权重保存到 `Model Results/MusicalNote_Model_CNN_wam08002.h5`
9. Cell 77 ~ 86：批量推理（避免 OOM），导出预测结果到 `Model Results/Model2Results.csv` 与 `Model2ResultsVal.csv`

### 示例 2：直接加载已训练模型进行推理

如果你只想跳过训练、直接复用仓库中已有的模型权重：

```python
import os, librosa, numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

BASE_PATH = '/Users/minako/Desktop/情报学/就职/衬衫猫/数据分析项目/audiodataanalysis'

# === 方式 A：使用 DNN（声学特征） ===
model_dnn = load_model(os.path.join(BASE_PATH, 'Model Results', 'MusicalNote_Model_wam08002.h5'))

def extract_features(wav_path):
    y, sr = librosa.load(wav_path, mono=True, duration=1.5)
    feats = [
        librosa.feature.chroma_stft(y=y, sr=sr).mean(),
        librosa.feature.rms(y=y).mean(),
        librosa.feature.spectral_centroid(y=y, sr=sr).mean(),
        librosa.feature.spectral_bandwidth(y=y, sr=sr).mean(),
        librosa.feature.spectral_rolloff(y=y, sr=sr).mean(),
        librosa.feature.zero_crossing_rate(y).mean(),
    ]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).mean(axis=1).tolist()
    return np.array(feats + mfcc).reshape(1, -1)

x = extract_features(os.path.join(BASE_PATH, 'All Audio Samples', 'C4-0.wav'))
pred = model_dnn.predict(x)
print('预测类别索引：', pred.argmax(axis=-1))

# === 方式 B：使用 CNN（频谱图） ===
model_cnn = load_model(os.path.join(BASE_PATH, 'Model Results', 'MusicalNote_Model_CNN_wam08002.h5'))
val_data = np.load(os.path.join(BASE_PATH, 'val_data.npz'))['arr_0']
print('CNN 验证集预测：', model_cnn.predict(val_data, batch_size=2).argmax(axis=-1))
```

> 类别索引对应 12 个音名（按 `LabelEncoder` 排序）：`A, A#, B, C, C#, D, D#, E, F, F#, G, G#`

### 示例 3：仅查看可视化与评估结果

跳过训练，仅运行 Notebook 中：
- Cell 31 ~ 41（探索性可视化）
- Cell 53、Cell 85（分类报告与混淆矩阵）

即可直接复现白皮书中的图表与指标。

---

## 五、目录结构

```
audiodataanalysis/
├── README.md                              # 本文件
├── Music_Note_Model.ipynb                 # 主 Jupyter Notebook（数据处理 + 训练 + 评估）
├── DeepLearning_Whitepaper_Team3.docx     # 项目白皮书
├── DeepLearning_Project_Team3.pptx        # 项目答辩 PPT
│
├── All Audio Samples/                     # 原始 .wav 音频（185 个，A2 ~ E5）
│   ├── A2-0.wav ~ A2-4.wav
│   ├── A#2-0.wav ~ A#2-4.wav
│   └── ...                                # 每个音高 5 次采样
│
├── All Audio Samples - Augmented/         # 数据增强后的 .wav（370 个）
│
├── img_data/                              # 由 .wav 生成的频谱图（370 张 .png）
│   ├── 1.png
│   └── ...
│
├── dataset.csv                            # 频谱图文件名清单
├── dataset.xlsx                           # 同上（Excel 版）
├── datasetEnhanced.csv                    # 完整声学特征 + 标签（DNN 输入）
├── datasetEnhancedAug.csv                 # 数据增强后的标签清单
├── model_ready.csv                        # Train/Val 划分标签清单
│
├── X_traini.csv                           # CNN 训练集图片文件顺序（分层划分）
├── X_testi.csv                            # CNN 验证集图片文件顺序
├── train_data.npz                         # 训练集图像 numpy 数组
├── val_data.npz                           # 验证集图像 numpy 数组
│
├── Model Results/                         # 训练产物 & 预测结果
│   ├── MusicalNote_Model_wam08002.h5      # Model 1（DNN）权重
│   ├── MusicalNote_Model_CNN_wam08002.h5  # Model 2（CNN）权重
│   ├── my_model.h5                        # 备份模型
│   ├── Training.csv / Testing.csv         # DNN 训练/验证预测
│   ├── Training2.csv / Testing2.csv       # CNN 训练/验证预测
│   ├── Model2Results.csv                  # CNN 训练集逐样本概率
│   └── Model2ResultsVal.csv               # CNN 验证集逐样本概率
│
└── Whitepaper/                            # 白皮书副本
    └── DeepLearning_Whitepaper_Team3.docx
```

### 数据流向图

```
.wav (All Audio Samples - Augmented/)
        │
        ├──► librosa.feature.*  ──►  datasetEnhanced.csv  ──►  [DNN: Model 1]
        │
        └──► plt.specgram       ──►  img_data/*.png       ──►  train/val_data.npz  ──►  [CNN: Model 2]
                                                                                              │
                                                                                              ▼
                                                                                 Model Results/*.h5
                                                                                 Model Results/*.csv
```

---

## 六、注意事项

1. **Cell 7 重复运行**：会向 `img_data/` 追加新图像，需先清空目录再运行。
2. **Cell 56 ~ 65 的目录操作**：使用 `shutil.rmtree` 会删除 `Train/` 与 `Validation/` 目录，请确认无其他重要文件。
3. **TensorFlow 内存泄漏**：Cell 77 / 78 采用了 `BATCH_SIZE=2` 的批处理推理来规避旧版 TF 在 `model.predict` 时的 OOM 问题；若你的环境 TF 版本较新，可直接调用 `model.predict(x_val)`。
4. **路径中的中文字符**：在 Windows 环境下可能引起路径解析问题，建议使用原始字符串 `r'...'` 或将项目移到全英文路径下。
5. **`librosa` API 变更**：旧版 API（如 `librosa.feature.spectral_centroid(x, sr=sr)`）在 librosa ≥ 0.10 后已强制要求关键字参数 `y=...`，运行报错时请相应调整。

---

## 七、参考与团队

- 项目作者：Team 3
- 详细方法与实验结果：请参阅 [DeepLearning_Whitepaper_Team3.docx](DeepLearning_Whitepaper_Team3.docx) 与 [DeepLearning_Project_Team3.pptx](DeepLearning_Project_Team3.pptx)

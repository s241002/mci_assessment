# 路面評価システム
MCI推定に際して使用したコード全体 + α

## モデル

■ 路面領域 + ひび割れ領域検出</br>
YOLOv11-segment に、路面／ひび割れ それぞれについて学習を行ったモデルを使用</br>
学習の方法等は公式ドキュメント参照</br>
Ultralytics Docs ： https://docs.ultralytics.com/ja

■ わだち掘れ深度推定</br>
DepthAnything V2 を使用</br>
モデルの使用方法等は以下を参考にするとよい</br>
DepthAnything V2 ： https://github.com/DepthAnything/Depth-Anything-V2
紹介 & 参照 ： https://huggingface.co/docs/transformers/main/model_doc/depth_anything_v2?utm_source=chatgpt.com

モデルファイルはリポジトリに含めていないため、以下の手順で手動ダウンロードしてください。

### 1. 必要なモデル

| モデル | 用途 | 配置先 |
|---|---|---|
| `road_model.onnx` | 道路領域検出 | `models/road_model.onnx` |
| `crack_model.onnx` | ひび割れ検出 | `models/crack_model.onnx` |
| Depth Anything V2 | 相対深度推定 | `models/Depth-Anything-V2/` |

### 1. ダウンロード

各モデルの配布元から必要なファイルをダウンロード



### 2. ファイルの配置

ダウンロードしたファイルを、以下のフォルダ構成になるように配置してください。

```text
project/
├── models/
│   ├── road_model.onnx
│   ├── crack_model.onnx
│   └── Depth-Anything-V2/
│       ├── depth_anything_v2/
│       └── checkpoints/
│           └── depth_anything_v2_vits.pth
├── pipeline.py
└── ...
```

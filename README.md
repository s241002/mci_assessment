# 路面評価システム
MCI推定に際して使用したコード全体 + α

## モデル

### ■ 路面領域 + ひび割れ領域検出</br>
YOLOv11-segment に、路面／ひび割れ それぞれについて学習を行ったモデルを使用</br>
学習の方法等は公式ドキュメント参照</br>
Ultralytics Docs ： https://docs.ultralytics.com/ja

### ■ わだち掘れ深度推定</br>
DepthAnything V2 を使用</br>
モデルの使用方法等</br>
DepthAnything V2 ： https://github.com/DepthAnything/Depth-Anything-V2</br>
紹介 & 参照 ： https://huggingface.co/docs/transformers/main/model_doc/depth_anything_v2</br></br>

### ONNXモデルの準備

今回のシステムでは、軽量化を行うために各モデルファイルをONNX形式に変換しています</br>
本レポジトリには、ONNX形式への変換に使用したコードを載せています（ onnx/model_export.py ）</br>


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

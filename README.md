# 路面評価システム
MCI推定に際して使用したコード全体 + α

## モデルのダウンロードと配置

本システムでは、道路領域検出・ひび割れ検出・路面のわだち候補検出に機械学習モデルを使用します。

モデルファイルはリポジトリに含めていないため、以下の手順で手動ダウンロードしてください。

### 1. 必要なモデル

| モデル | 用途 | 配置先 |
|---|---|---|
| `road_model.onnx` | 道路領域検出 | `models/road_model.onnx` |
| `crack_model.onnx` | ひび割れ検出 | `models/crack_model.onnx` |
| Depth Anything V2 | 相対深度推定 | `models/Depth-Anything-V2/` |

### 2. ダウンロード

各モデルの配布元から必要なファイルをダウンロードしてください。

※ ダウンロード先や取得方法は、各モデルのライセンス・配布条件に従ってください。

### 3. ファイルの配置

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

### 4. 配置の確認

以下のファイルが存在することを確認してください。

- `models/road_model.onnx`
- `models/crack_model.onnx`
- `models/Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth`

ファイルが正しく配置されていない場合、プログラムの実行時にモデル読み込みエラーが発生します。

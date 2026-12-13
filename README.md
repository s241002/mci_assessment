# 路面評価システム
MCI推定に際して使用したコード全体 + α</br></br>

※ もし本格的にこのシステムを実装したいと考えている場合は、このコードをそのまま使うのではなくこれを基に自前で作ることをお勧めします

## 実行

### ■ 動作環境

- OS ： Windows
- Python ： 3.12系

### ■ 必要なライブラリ

本プロジェクトでは、以下のライブラリを使用しています

- OpenCV ： 画像・動画処理
- NumPy ： 数値計算
- ONNX Runtime ： ONNXモデルの実行
- scikit-image ： 画像処理
- pandas ： CSVデータ処理
- PyProj ： 緯度・経度の座標変換
- PyTorch ： Depth Anything V2の実行

インストール

```
python -m pip install -r requirements.txt
```

### ■ ファイル配置等

メインのプログラムでは、GitHubへのプッシュの過程を挟んでいるため、そのまま実行することは出来ません</br>
実行に使用するファイルは以下の通りです</br>

- requirements.txt

#### local_mci フォルダ
- main_local.py
- writer_local.py
- local_mci_mapping/map_gen_local.py

#### main フォルダ
- crack.py
- rutting.py
- flatness.py
- models/crack_model.onnx　# YOLOモデル①
- models/road_model.onnx　# YOLOモデル②
- mci_mapping/config/cities.json

※ DepthAnything V2 モデルについては、次項”モデル”を参照してください</br>

#### 配置

```
main/
│
├── requirements.txt
│
├── main_local.py
├── writer_local.py
│
├── flatness.py
├── crack.py
├── rutting.py
│
├── input/
│　 ├──session〇〇
│　 │   ├── sensor_log.csv
│　 │   └── video.mp4
│　 ├──session〇〇
│　 │   ├── sensor_log.csv
│   …　 └── video.mp4
│
├── output/
│
├── models/
│　 ├── crack_model.onnx
│　 ├── road_model.onnx
│　 └── Depth-Anything-V2/ #手動ダウンロード
│
└── local_mci_mapping/
    ├── config/
    │   └── cities.json
    │
    ├── map_gen_local.py
    │
    └── local_maps/
        └── maps/ #自動生成
```

#### 実行

- 実行
```
python main_local.py
```
- 特定のセッションのみ実行
```
python main_local.py --session session〇〇
```

## モデル

### ■ 路面領域 + ひび割れ領域検出</br>
YOLOv11-segment に、路面／ひび割れ それぞれについて学習を行ったモデルを使用しています</br>
学習の方法等は公式ドキュメント参照してください</br>
Ultralytics Docs（ 公式ドキュメント ）： https://docs.ultralytics.com/ja

### ■ わだち掘れ深度推定</br>
DepthAnything V2 を使用しています</br>
モデルの使用方法やダウンロードは以下を参照してください</br>
DepthAnything V2 ： https://github.com/DepthAnything/Depth-Anything-V2</br>
紹介 ： https://huggingface.co/docs/transformers/main/model_doc/depth_anything_v2</br></br>


今回のシステムでは、軽量化のためにYOLOモデルファイルをONNX形式に変換しています</br>
本レポジトリには、ONNX形式への変換に使用したコードを載せています（ onnx/model_export.py ）</br>

## 地図

処理の終了後、専用のレポジトリにデータをプッシュし、地図を生成します</br>
個人情報保護等の観点からレポジトリは非公開にし、許可されたユーザのみがアクセス可能です

### 地図生成

マップを生成するには、事前に表示範囲を緯度経度で指定しておく必要があります</br>
複数の範囲を指定することで、地図を複数枚に分けることも可能です</br>
main/mci_mapping/config/cities.json に柏市の例が記載されています</br>

- min_lat ： マップ左端
- max_lat ： マップ右端
- min_lon ： マップ上端
- max_lon ： マップ下端

### ライブラリ
MapLibre GL JS
(背景地図：CARTO Positron)

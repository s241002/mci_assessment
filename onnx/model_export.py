from ultralytics import YOLO

def export_to_onnx():
    print("1. 道路モデル (road_model.pt) をONNX変換中...")
    road_model = YOLO("models/road_model.pt")
    # opset=17, imgsz=640, simplify=True で変換
    road_onnx = road_model.export(format="onnx", imgsz=640, opset=17, simplify=True)
    print(f" -> 完了: {road_onnx}")

    print("\n2. ひび割れモデル (crack_model.pt) をONNX変換中...")
    crack_model = YOLO("models/crack_model.pt")
    crack_onnx = crack_model.export(format="onnx", imgsz=640, opset=17, simplify=True)
    print(f" -> 完了: {crack_onnx}")

if __name__ == "__main__":
    export_to_onnx()
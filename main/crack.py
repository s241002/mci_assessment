import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from skimage.morphology import skeletonize


class RoadMaskPredictor:
    """road_mask.py の YOLOv11-seg 推論処理。"""

    def __init__(self, model_path, num_threads=4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        print("\n=== ROAD MODEL ===")
        for x in self.session.get_inputs():
            print("INPUT:", x.name, x.shape)
        for x in self.session.get_outputs():
            print("OUTPUT:", x.name, x.shape)

        input_shape = self.session.get_inputs()[0].shape
        if len(input_shape) >= 4 and isinstance(input_shape[2], int):
            self.model_img_size = input_shape[2]
        else:
            self.model_img_size = 640

    def predict_mask(self, img_bgr):
        h, w = img_bgr.shape[:2]

        img_resized = cv2.resize(
            img_bgr, (self.model_img_size, self.model_img_size)
        )
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        input_tensor = img_rgb.astype(np.float32) / 255.0
        input_tensor = input_tensor.transpose(2, 0, 1)[None, ...]

        outputs = self.session.run(
            self.output_names, {self.input_name: input_tensor}
        )
        raw_mask_small = self._process_outputs(outputs)

        return cv2.resize(
            raw_mask_small, (w, h), interpolation=cv2.INTER_NEAREST
        )

    @staticmethod
    def _process_outputs(outputs):
        preds = np.squeeze(outputs[0])
        protos = np.squeeze(outputs[1])

        num_mask_coefficients = protos.shape[0]
        boxes_and_scores = preds[:-num_mask_coefficients, :]
        mask_coeffs = preds[-num_mask_coefficients:, :]

        scores = np.max(boxes_and_scores[4:, :], axis=0)

        if len(scores) == 0 or np.max(scores) < 0.25:
            return np.zeros(
                (protos.shape[1], protos.shape[2]), dtype=np.uint8
            )

        best_idx = np.argmax(scores)
        best_coeff = mask_coeffs[:, best_idx]

        combined_mask = np.tensordot(
            best_coeff, protos, axes=([0], [0])
        )
        sigmoid_mask = 1.0 / (1.0 + np.exp(-combined_mask))
        return (sigmoid_mask > 0.5).astype(np.uint8) * 255


class CrackMaskPredictor:

    def __init__(self, onnx_path, input_size=(640, 640), conf_thres=0.005):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        print("\n=== CRACK MODEL ===")
        for x in self.session.get_inputs():
            print("INPUT:", x.name, x.shape)
        for x in self.session.get_outputs():
            print("OUTPUT:", x.name, x.shape)

        self.input_size = input_size
        self.conf_thres = conf_thres

    def predict_mask(self, img_bgr):
        if img_bgr is None:
            return None

        orig_h, orig_w = img_bgr.shape[:2]
        resized = cv2.resize(img_bgr, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = np.expand_dims(tensor, axis=0)

        outputs = self.session.run(
            self.output_names, {self.input_name: tensor}
        )

        preds = np.squeeze(outputs[0])
        protos = np.squeeze(outputs[1])

        if preds.ndim == 2:
            num_mask_coeffs = protos.shape[0]
            boxes_and_scores = preds[:-num_mask_coeffs, :]
            mask_coeffs = preds[-num_mask_coeffs:, :]

            if boxes_and_scores.shape[0] > 4:
                scores = np.max(boxes_and_scores[4:, :], axis=0)
            else:
                scores = boxes_and_scores[0, :]

            keep_indices = np.where(scores > self.conf_thres)[0]

            if not hasattr(self, "debug_count"):
                self.debug_count = 0

            self.debug_count += 1

            if self.debug_count % 30 == 1:
                print(
                    f"[crack score] "
                    f"max={np.max(scores):.4f}, "
                    f"min={np.min(scores):.4f}, "
                    f"detected={np.sum(scores > self.conf_thres)}"
                )

            if len(keep_indices) > 0:
                selected_coeffs = mask_coeffs[:, keep_indices]
                proto_flat = protos.reshape(protos.shape[0], -1)

                combined = np.dot(selected_coeffs.T, proto_flat)
                combined = 1.0 / (1.0 + np.exp(-combined))
                combined_mask = np.max(combined, axis=0).reshape(
                    protos.shape[1], protos.shape[2]
                )

                binary_mask = (combined_mask > 0.5).astype(np.uint8) * 255

                if self.debug_count % 30 == 1:
                    print(
                        f"[crack mask] "
                        f"max={combined_mask.max():.4f}, "
                        f"white={np.mean(binary_mask > 0):.2f}%"
                    )

                mask_resized = cv2.resize(
                    binary_mask, self.input_size,
                    interpolation=cv2.INTER_NEAREST,
                )
                return cv2.resize(
                    mask_resized, (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST,
                )

        return np.zeros((orig_h, orig_w), dtype=np.uint8)


def process_road_mask_simple(
    raw_mask,
    far_cutoff_ratio=0.4,
    seed_y_ratio=0.90,
    seed_width_ratio=0.5,
):
    """道路マスクを遠方カット・ノイズ除去し、手前と連結した領域を抽出する。"""
    h, w = raw_mask.shape

    cutoff_y = int(h * far_cutoff_ratio)
    work_mask = raw_mask.copy()
    work_mask[:cutoff_y, :] = 0

    if np.sum(work_mask) == 0:
        return np.zeros_like(raw_mask)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    opened_mask = cv2.morphologyEx(work_mask, cv2.MORPH_OPEN, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, kernel_close)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        closed_mask
    )

    if num_labels <= 1:
        contours, _ = cv2.findContours(
            closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            fallback = np.zeros_like(closed_mask)
            largest = max(contours, key=cv2.contourArea)
            cv2.drawContours(
                fallback, [largest], -1, 255, thickness=cv2.FILLED
            )
            return fallback
        return np.zeros_like(raw_mask)

    seed_y_start = int(h * seed_y_ratio)
    seed_x_start = int(w * (0.5 - seed_width_ratio / 2.0))
    seed_x_end = int(w * (0.5 + seed_width_ratio / 2.0))

    seed_labels = np.unique(
        labels[seed_y_start:h, seed_x_start:seed_x_end]
    )
    valid_labels = [label for label in seed_labels if label != 0]

    final_mask = np.zeros_like(closed_mask)
    if valid_labels:
        for label in valid_labels:
            final_mask[labels == label] = 255
    else:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        final_mask[labels == largest_label] = 255

    contours, _ = cv2.findContours(
        final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled_mask = np.zeros_like(final_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(
            filled_mask, [largest], -1, 255, thickness=cv2.FILLED
        )

    return filled_mask


def get_robust_road_roi(road_mask):
    """道路マスク外形からBEV変換用の四隅を取得する。"""
    contours, _ = cv2.findContours(
        road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("道路領域が見つかりません。")

    max_contour = max(contours, key=cv2.contourArea)
    pts = max_contour.reshape(-1, 2)

    y_min = np.min(pts[:, 1])
    top_line_pts = pts[np.abs(pts[:, 1] - y_min) <= 5]
    top_left = top_line_pts[np.argmin(top_line_pts[:, 0])]
    top_right = top_line_pts[np.argmax(top_line_pts[:, 0])]

    y_max = np.max(pts[:, 1])
    bottom_line_pts = pts[np.abs(pts[:, 1] - y_max) <= 5]
    bottom_left = bottom_line_pts[np.argmin(bottom_line_pts[:, 0])]
    bottom_right = bottom_line_pts[np.argmax(bottom_line_pts[:, 0])]

    return np.float32([top_left, top_right, bottom_right, bottom_left])


def calculate_crack_ratio_bev(
    road_mask, crack_mask, grid_cols=40, grid_rows=30, cell_px=10
):
    """BEV変換後、ひび割れ骨格を含むグリッド割合からC(%)を算出する。"""
    _, road_bin = cv2.threshold(
        road_mask, 127, 255, cv2.THRESH_BINARY
    )
    _, crack_bin = cv2.threshold(
        crack_mask, 127, 255, cv2.THRESH_BINARY
    )

    try:
        roi_pts = get_robust_road_roi(road_bin)
    except ValueError:
        return 0.0

    bev_w = grid_cols * cell_px
    bev_h = grid_rows * cell_px
    dst_pts = np.float32([
        [0, 0],
        [bev_w - 1, 0],
        [bev_w - 1, bev_h - 1],
        [0, bev_h - 1],
    ])

    transform = cv2.getPerspectiveTransform(roi_pts, dst_pts)
    bev_crack = cv2.warpPerspective(
        crack_bin, transform, (bev_w, bev_h),
        flags=cv2.INTER_NEAREST,
    )

    # 元の crack_analyze.py と同じく、BEV道路領域は全面を有効領域とする。
    bev_road = np.full((bev_h, bev_w), 255, dtype=np.uint8)

    bev_skel_bool = skeletonize(bev_crack > 127)
    bev_road_bin = bev_road > 127

    road_grid_count = 0
    crack_grid_count = 0

    for row in range(grid_rows):
        for col in range(grid_cols):
            x = col * cell_px
            y = row * cell_px
            cell_road = bev_road_bin[y:y + cell_px, x:x + cell_px]
            cell_skel = bev_skel_bool[y:y + cell_px, x:x + cell_px]

            if np.mean(cell_road) >= 0.5:
                road_grid_count += 1
                if np.any(cell_skel):
                    crack_grid_count += 1

    if road_grid_count == 0:
        return 0.0
    return crack_grid_count / road_grid_count * 100.0


class CrackAnalyzer:
    """
    pipeline.py から呼び出すひび割れ解析クラス。

    calculate(frame) はひび割れ率 C(%) を返す。
    """

    def __init__(
        self,
        road_model_path,
        crack_model_path,
        debug_dir=None,
        far_cutoff_ratio=0.4,
        seed_y_ratio=0.90,
        seed_width_ratio=0.50,
        conf_thres=0.25,
    ):
        self.road_predictor = RoadMaskPredictor(road_model_path)
        self.crack_predictor = CrackMaskPredictor(
            crack_model_path, conf_thres=conf_thres
        )

        self.far_cutoff_ratio = far_cutoff_ratio
        self.seed_y_ratio = seed_y_ratio
        self.seed_width_ratio = seed_width_ratio

        self.debug_dir = Path(debug_dir) if debug_dir is not None else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

    def calculate(self, frame, frame_id=None):
        if frame is None:
            return 0.0

        raw_road_mask = self.road_predictor.predict_mask(frame)
        road_mask = process_road_mask_simple(
            raw_road_mask,
            far_cutoff_ratio=self.far_cutoff_ratio,
            seed_y_ratio=self.seed_y_ratio,
            seed_width_ratio=self.seed_width_ratio,
        )

        raw_crack_mask = self.crack_predictor.predict_mask(frame)

        # 道路領域外のひび割れ検出を除外する。
        crack_mask = cv2.bitwise_and(raw_crack_mask, road_mask)

        if np.any(road_mask > 127) and np.any(crack_mask > 127):
            crack_ratio = calculate_crack_ratio_bev(
                road_mask, crack_mask,
                grid_cols=40, grid_rows=30, cell_px=10,
            )
        else:
            crack_ratio = 0.0

        if self.debug_dir is not None:
            vis = frame.copy()
            overlay = vis.copy()
            overlay[road_mask > 127] = (255, 0, 0)   # 道路領域：青
            overlay[crack_mask > 127] = (0, 0, 255)  # ひび割れ：赤
            vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

            if frame_id is None:
                filename = "frame_overlay.jpg"
            else:
                filename = f"frame_{int(frame_id):06d}_overlay.jpg"

            cv2.imwrite(str(self.debug_dir / filename), vis)

        return float(crack_ratio)

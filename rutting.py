
"""Depth Anything V2 based rut candidate analyzer.

注意:
- 単眼の相対深度から物理的なmm値は直接算出できない。
- 未校正時は D=None とし、MCI用の物理量と混同しない。
- 左右の相対深度差と候補領域を参考指標として出力する。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    roi_top: float = 0.40
    roi_bottom: float = 0.95
    roi_left: float = 0.06
    roi_right: float = 0.94
    thresholds: tuple[float, float, float] = (0.18, 0.33, 0.55)
    modes: tuple[str, str, str] = ("very_high", "high", "normal")
    appearance_weight: float = 0.70

    # 左右領域の境界。画像幅に対する割合
    center_ratio: float = 0.50

    # 相対深度差を比較する際の周辺領域幅
    reference_width_ratio: float = 0.12


def roi_mask(shape, cfg):
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    y1 = max(0, round(h * cfg.roi_top))
    y2 = min(h, round(h * cfg.roi_bottom))
    x1 = max(0, round(w * cfg.roi_left))
    x2 = min(w, round(w * cfg.roi_right))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROIが空です。")

    mask[y1:y2, x1:x2] = 255
    return mask


def odd_kernel(pixels, maximum):
    value = max(3, int(round(pixels)))
    if value % 2 == 0:
        value += 1
    limit = maximum if maximum % 2 else maximum - 1
    return max(1, min(value, limit))


def to_float_depth(depth):
    arr = np.asarray(depth)

    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] in (3, 4):
            arr = cv2.cvtColor(
                arr[:, :, :3].astype(np.float32),
                cv2.COLOR_RGB2GRAY,
            )
        else:
            raise ValueError(f"Invalid depth shape: {arr.shape}")

    if arr.ndim != 2:
        raise ValueError(f"Invalid depth dimensions: {arr.shape}")

    out = arr.astype(np.float32)

    if not np.isfinite(out).all():
        valid = out[np.isfinite(out)]
        median = float(np.median(valid)) if valid.size else 0.0
        out = np.nan_to_num(out, nan=median, posinf=median, neginf=median)

    return out


def horizontal_local_residual(surface, sign):
    h, w = surface.shape
    smoothed = cv2.GaussianBlur(surface, (3, 3), 0)
    results = []

    for fraction in (0.075, 0.16, 0.30):
        kx = odd_kernel(w * fraction, w)
        baseline = cv2.boxFilter(
            smoothed,
            ddepth=-1,
            ksize=(kx, 1),
            normalize=True,
        )

        response = (
            baseline - smoothed
            if sign == "fall"
            else smoothed - baseline
        )
        results.append(np.maximum(response, 0))

    return np.maximum.reduce(results)


def normalize_evidence(response, roi, minimum_scale=1e-5):
    values = response[roi > 0]
    p95 = float(np.percentile(values, 95)) if values.size else 0.0

    if not np.isfinite(p95) or p95 <= minimum_scale:
        return np.zeros_like(response, dtype=np.float32), 0.0

    return np.clip(response / p95, 0, 1).astype(np.float32), p95


def depth_evidence(depth, roi):
    dep = to_float_depth(depth)

    fall, fall_scale = normalize_evidence(
        horizontal_local_residual(dep, "fall"), roi
    )
    rise, rise_scale = normalize_evidence(
        horizontal_local_residual(dep, "rise"), roi
    )

    return {
        "fall": fall,
        "rise": rise,
        "fall_p95": fall_scale,
        "rise_p95": rise_scale,
        "depth": dep,
    }


def appearance_evidence(image_bgr, roi):
    gray = cv2.cvtColor(
        image_bgr, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    dark = horizontal_local_residual(gray, "fall")
    return normalize_evidence(dark, roi, minimum_scale=0.25)


def analyze(depth, original_bgr, preprocessed_depth=None,
            cfg=DetectionConfig()):
    h, w = original_bgr.shape[:2]

    if to_float_depth(depth).shape != (h, w):
        raise ValueError("Depth array and image dimensions do not match")

    roi = roi_mask((h, w), cfg)
    orig = depth_evidence(depth, roi)

    depth_fall = orig["fall"].copy()
    depth_rise = orig["rise"].copy()
    prep_info = None

    if preprocessed_depth is not None:
        prep_info = depth_evidence(preprocessed_depth, roi)
        depth_fall = np.maximum(depth_fall, prep_info["fall"])
        depth_rise = np.maximum(depth_rise, prep_info["rise"])

    texture, texture_scale = appearance_evidence(original_bgr, roi)

    score = np.maximum(
        depth_fall,
        cfg.appearance_weight * texture,
    )
    score = np.where(roi > 0, score, 0).astype(np.float32)

    masks = {
        name: np.where(
            (score >= threshold) & (roi > 0),
            255,
            0,
        ).astype(np.uint8)
        for name, threshold in zip(cfg.modes, cfg.thresholds)
    }

    return {
        "roi": roi,
        "score": score,
        "depth_fall": depth_fall,
        "depth_rise": depth_rise,
        "appearance": texture,
        "masks": masks,
        "original_depth": orig["depth"],
        "preprocessed_depth": (
            prep_info["depth"] if prep_info is not None else None
        ),
        "diagnostics": {
            "depth_fall_p95": orig["fall_p95"],
            "depth_rise_p95": orig["rise_p95"],
            "preprocessed_fall_p95": (
                prep_info["fall_p95"] if prep_info else None
            ),
            "appearance_p95": texture_scale,
        },
    }


def calculate_relative_side_scores(result, cfg):
    """左右の候補強度を相対指標として集計する。"""
    score = result["score"]
    roi = result["roi"]

    h, w = score.shape
    center = int(w * cfg.center_ratio)

    left_roi = roi.copy()
    left_roi[:, center:] = 0

    right_roi = roi.copy()
    right_roi[:, :center] = 0

    def side_stats(side_roi):
        values = score[side_roi > 0]

        if values.size == 0:
            return {
                "relative_score": 0.0,
                "candidate_percent": 0.0,
            }

        return {
            "relative_score": round(
                float(np.mean(values)), 4
            ),
            "candidate_percent": round(
                float(np.mean(values >= 0.33) * 100), 2
            ),
        }

    return {
        "left": side_stats(left_roi),
        "right": side_stats(right_roi),
    }


def estimate_rutting_depth(result, cfg):
    """
    相対深度から左右の参考D値を作る。

    注意:
    返す値は物理的なmmではなく、未校正のmm相当参考値。
    """
    score = result["depth_fall"]
    roi = result["roi"]

    h, w = score.shape
    center = int(w * cfg.center_ratio)

    left_roi = roi.copy()
    left_roi[:, center:] = 0

    right_roi = roi.copy()
    right_roi[:, :center] = 0

    def estimate_side(side_roi):
        values = score[side_roi > 0]

        if values.size == 0:
            return 0.0, 0.0

        # 強い深度差の上位部分を集計
        candidate_values = values[values >= 0.33]

        if candidate_values.size == 0:
            return 0.0, 0.0

        relative_depth = float(
            np.percentile(candidate_values, 75)
        )

        candidate_ratio = float(
            candidate_values.size / values.size
        )

        return relative_depth, candidate_ratio

    left_relative, left_ratio = estimate_side(left_roi)
    right_relative, right_ratio = estimate_side(right_roi)

    # 未校正の便宜的な換算係数。
    # 実測mmとの対応を示すものではない。
    scale = 10.0

    left_mm_equivalent = left_relative * scale
    right_mm_equivalent = right_relative * scale

    # 両側の候補がない場合も数値を返す。
    # これは「損傷なし」ではなく「候補を検出できなかった」ことを表す。
    d_estimate = (
        left_mm_equivalent + right_mm_equivalent
    ) / 2.0

    confidence = min(
        1.0,
        (left_ratio + right_ratio) * 2.0
    )

    return {
        "D": round(d_estimate, 2),
        "D_left_mm": round(left_mm_equivalent, 2),
        "D_right_mm": round(right_mm_equivalent, 2),
        "confidence": round(confidence, 3),
        "calibration_status": "uncalibrated_estimate",
        "unit_note": "mm相当の参考スコア。物理的なmmではない。",
    }


def display_grayscale(data, roi=None, symmetric=False):
    arr = to_float_depth(data)
    values = arr[roi > 0] if roi is not None else arr.ravel()

    if values.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    if symmetric:
        low = 0.0
        high = float(np.percentile(np.maximum(values, 0), 95))
    else:
        low, high = (
            float(p) for p in np.percentile(values, (1, 99))
        )

    if high <= low + 1e-7:
        return np.zeros(arr.shape, dtype=np.uint8)

    return (
        np.clip((arr - low) / (high - low), 0, 1) * 255
    ).astype(np.uint8)


def heatmap(score, roi=None):
    values = np.clip(score, 0, 1)
    colored = cv2.applyColorMap(
        (values * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )

    if roi is not None:
        colored[roi == 0] = (35, 35, 35)

    return colored


def overlay(image_bgr, mask, roi, color=(30, 50, 255)):
    vis = image_bgr.copy()
    colored = np.empty_like(vis)
    colored[:] = color

    chosen = mask > 0

    if np.any(chosen):
        blended = cv2.addWeighted(
            vis, 0.40, colored, 0.60, 0
        )
        vis[chosen] = blended[chosen]

    ys, xs = np.where(roi > 0)

    if len(xs):
        cv2.rectangle(
            vis,
            (int(xs.min()), int(ys.min())),
            (int(xs.max()), int(ys.max())),
            (0, 225, 255),
            2,
        )

    return vis


def render_tile(img, label, size=(580, 340)):
    width, height = size

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    scaled = cv2.resize(
        img, (width, height),
        interpolation=cv2.INTER_AREA,
    )

    cv2.rectangle(
        scaled, (0, 0), (width, 32),
        (18, 18, 18), -1,
    )
    cv2.putText(
        scaled, label, (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63, (240, 240, 240), 1, cv2.LINE_AA,
    )

    return scaled


def make_comparison(original_bgr, result, mode="very_high"):
    fall_mask = np.where(
        (result["depth_fall"] >= 0.18) & (result["roi"] > 0),
        255, 0,
    ).astype(np.uint8)

    rise_mask = np.where(
        (result["depth_rise"] >= 0.18) & (result["roi"] > 0),
        255, 0,
    ).astype(np.uint8)

    texture_mask = np.where(
        (result["appearance"] >= 0.18) & (result["roi"] > 0),
        255, 0,
    ).astype(np.uint8)

    tiles = [
        render_tile(original_bgr, "Original image"),
        render_tile(
            display_grayscale(result["original_depth"]),
            "Original relative depth",
        ),
        render_tile(
            overlay(original_bgr, result["masks"][mode], result["roi"]),
            "Combined candidates",
        ),
        render_tile(
            overlay(original_bgr, fall_mask, result["roi"]),
            "Depth dips",
        ),
        render_tile(
            overlay(
                original_bgr, rise_mask, result["roi"],
                (255, 120, 30),
            ),
            "Opposite depth direction",
        ),
        render_tile(
            overlay(
                original_bgr, texture_mask, result["roi"],
                (0, 180, 255),
            ),
            "Dark surface texture",
        ),
    ]

    return cv2.vconcat([
        cv2.hconcat(tiles[:3]),
        cv2.hconcat(tiles[3:]),
    ])


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success, payload = cv2.imencode(
        path.suffix or ".png", image
    )

    if not success:
        raise RuntimeError(f"Cannot encode image: {path}")

    payload.tofile(str(path))


def save_diagnostics(output_folder, original_bgr, result,
                     main_mode="very_high", cfg=DetectionConfig()):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    roi = result["roi"]

    write_image(
        output_folder / "relative_depth.png",
        display_grayscale(result["original_depth"]),
    )
    write_image(
        output_folder / "candidate_strength.png",
        heatmap(result["score"], roi),
    )
    write_image(
        output_folder / "comparison.png",
        make_comparison(original_bgr, result, main_mode),
    )

    for mode, mask in result["masks"].items():
        write_image(
            output_folder / f"candidate_mask_{mode}.png",
            mask,
        )
        write_image(
            output_folder / f"overlay_{mode}.png",
            overlay(original_bgr, mask, roi),
        )

    roi_count = int(np.count_nonzero(roi))

    percentages = {
        mode: round(
            float(np.count_nonzero(mask)) / roi_count * 100, 2
        ) if roi_count else 0.0
        for mode, mask in result["masks"].items()
    }

    side_scores = calculate_relative_side_scores(result, cfg)

    return {
        "candidate_percent": percentages,
        "mean_candidate_strength": float(
            np.mean(result["score"][roi > 0])
        ) if roi_count else 0.0,
        "side_scores": side_scores,
        "diagnostics": result["diagnostics"],
        "note": "相対指標のみ。物理的なmm値は未校正。",
    }


class RuttingAnalyzer:
    """Depth Anything V2 based rut candidate analyzer."""

    def __init__(
        self,
        model_dir,
        output_dir,
        encoder="vits",
        checkpoint_dir=None,
        config=DetectionConfig(),
        mode="very_high",
        save_full_diagnostics=False,
    ):
        self.model_dir = Path(model_dir)
        self.checkpoint_dir = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else self.model_dir / "checkpoints"
        )
        self.output_dir = Path(output_dir)
        self.encoder = encoder
        self.config = config
        self.mode = mode
        self.save_full_diagnostics = save_full_diagnostics

        if mode not in config.modes:
            raise ValueError(
                f"Unknown mode: {mode}. Choose from {config.modes}"
            )

        self.model, self.device = self._load_model()

    def _load_model(self):
        import torch

        checkpoint = (
            self.checkpoint_dir
            / f"depth_anything_v2_{self.encoder}.pth"
        )

        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Depth Anything V2 repository not found: {self.model_dir}"
            )

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Depth Anything V2 checkpoint not found: {checkpoint}"
            )

        model_dir_text = str(self.model_dir.resolve())

        if model_dir_text not in sys.path:
            sys.path.insert(0, model_dir_text)

        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except ImportError as exc:
            raise ImportError(
                "depth_anything_v2 を読み込めません。"
                "model_dirが公式リポジトリのルートか確認してください。"
            ) from exc

        model_configs = {
            "vits": {
                "encoder": "vits",
                "features": 64,
                "out_channels": [48, 96, 192, 384],
            },
            "vitb": {
                "encoder": "vitb",
                "features": 128,
                "out_channels": [96, 192, 384, 768],
            },
            "vitl": {
                "encoder": "vitl",
                "features": 256,
                "out_channels": [256, 512, 1024, 1024],
            },
        }

        if self.encoder not in model_configs:
            raise ValueError(
                f"Unsupported encoder: {self.encoder}"
            )

        model = DepthAnythingV2(
            **model_configs[self.encoder]
        )

        try:
            state = torch.load(
                str(checkpoint),
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            state = torch.load(
                str(checkpoint), map_location="cpu"
            )

        model.load_state_dict(state)

        if torch.cuda.is_available():
            device = "cuda"
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            device = "mps"
        else:
            device = "cpu"

        model = model.to(device).eval()

        print(
            f"[Rutting] Depth Anything V2 "
            f"{self.encoder} loaded: {device}"
        )

        return model, device

    def calculate(self, frame_bgr, frame_id):
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError(
                f"Empty frame: frame_id={frame_id}"
            )

        depth = self.model.infer_image(frame_bgr)
        result = analyze(
            depth,
            frame_bgr,
            cfg=self.config,
        )

        frame_folder = (
            self.output_dir / f"frame_{int(frame_id):06d}"
        )
        frame_folder.mkdir(parents=True, exist_ok=True)

        report = save_diagnostics(
            frame_folder,
            frame_bgr,
            result,
            main_mode=self.mode,
            cfg=self.config,
        )

        
        depth_estimate = estimate_rutting_depth(
            result,
            self.config,
        )

        return {
            **depth_estimate,
            "frame_id": int(frame_id),
            "candidate_percent": report["candidate_percent"],
            "mean_candidate_strength": report[
                "mean_candidate_strength"
            ],
            "diagnostics": report["diagnostics"],
            "output_dir": str(frame_folder),
            "note": (
                "未校正の相対深度に基づくmm相当参考値。"
                "実測わだち深さではありません。"
            ),
        }


    def close(self):
        self.model = None

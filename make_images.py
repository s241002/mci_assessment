
from pathlib import Path
import argparse

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from crack import (
    RoadMaskPredictor,
    CrackMaskPredictor,
    process_road_mask_simple,
    get_robust_road_roi,
    calculate_crack_ratio_bev,
)
from flatness import RoadFlatnessCalculator
from rutting import RuttingAnalyzer


# =========================================================
# パス設定
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output" / "images"

ROAD_MODEL = BASE_DIR / "models" / "road_model.onnx"
CRACK_MODEL = BASE_DIR / "models" / "crack_model.onnx"

RUTTING_MODEL_DIR = BASE_DIR / "models" / "Depth-Anything-V2"
RUTTING_CHECKPOINT_DIR = RUTTING_MODEL_DIR / "checkpoints"

DEFAULT_EVERY = 30
DEFAULT_SPEED = 4.16
WINDOW_SIZE = 10


# =========================================================
# 共通処理
# =========================================================

def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def make_overlay(frame, road_mask, crack_mask):
    overlay = frame.copy()

    overlay[road_mask > 127] = (255, 0, 0)
    overlay[crack_mask > 127] = (0, 0, 255)

    return cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)


# =========================================================
# ひび割れ：BEV画像の生成
# =========================================================

def make_bev_images(road_mask, crack_mask):
    """
    crack.py の calculate_crack_ratio_bev と同じ変換条件で
    道路マスク・ひび割れマスクのBEV画像を作成する。
    """

    grid_cols = 40
    grid_rows = 30
    cell_px = 10

    bev_w = grid_cols * cell_px
    bev_h = grid_rows * cell_px

    roi_pts = get_robust_road_roi(road_mask)

    dst_pts = np.float32([
        [0, 0],
        [bev_w - 1, 0],
        [bev_w - 1, bev_h - 1],
        [0, bev_h - 1],
    ])

    transform = cv2.getPerspectiveTransform(roi_pts, dst_pts)

    bev_road = cv2.warpPerspective(
        road_mask,
        transform,
        (bev_w, bev_h),
        flags=cv2.INTER_NEAREST,
    )

    bev_crack = cv2.warpPerspective(
        crack_mask,
        transform,
        (bev_w, bev_h),
        flags=cv2.INTER_NEAREST,
    )

    # 道路とひび割れを重ねたBEV画像
    bev_overlay = cv2.cvtColor(bev_road, cv2.COLOR_GRAY2BGR)
    bev_overlay[bev_crack > 127] = (0, 0, 255)

    return bev_road, bev_crack, bev_overlay


# =========================================================
# 平坦性：σ計算とグラフ
# =========================================================

def calculate_flatness(sensor_df):
    if "accel_z_g" not in sensor_df.columns:
        raise ValueError("sensor_log.csv に accel_z_g 列がありません。")

    if "frame_id" not in sensor_df.columns:
        raise ValueError("sensor_log.csv に frame_id 列がありません。")

    accel = pd.to_numeric(
        sensor_df["accel_z_g"], errors="coerce"
    ).fillna(0).to_numpy()

    frame_ids = pd.to_numeric(
        sensor_df["frame_id"], errors="coerce"
    ).fillna(-1).astype(int).to_numpy()

    if "speed_m_s" in sensor_df.columns:
        speeds = pd.to_numeric(
            sensor_df["speed_m_s"], errors="coerce"
        ).to_numpy()
    else:
        speeds = np.full(len(sensor_df), DEFAULT_SPEED)

    calculator = RoadFlatnessCalculator(sample_rate_hz=10.0)

    sigma_by_frame = {}
    results = []

    for start in range(0, len(accel) - WINDOW_SIZE + 1, WINDOW_SIZE):
        end = start + WINDOW_SIZE

        chunk_accel = accel[start:end]
        chunk_speed = speeds[start:end]

        valid_speeds = chunk_speed[
            np.isfinite(chunk_speed)
        ]

        if len(valid_speeds) > 0:
            mean_speed = float(np.mean(valid_speeds))
            if mean_speed <= 0.5:
                mean_speed = DEFAULT_SPEED
        else:
            mean_speed = DEFAULT_SPEED

        result = calculator.calculate_sigma(
            chunk_accel,
            speed_mps=mean_speed,
        )

        chunk_frame_ids = frame_ids[start:end]

        for frame_id in chunk_frame_ids:
            if frame_id >= 0:
                sigma_by_frame[frame_id] = result["sigma_mm"]

        results.append({
            "start_sec": start / 10.0,
            "end_sec": end / 10.0,
            "sigma_mm": result["sigma_mm"],
            "stuck_ratio": result["stuck_ratio"],
            "is_valid": result["is_valid"],
        })

    result_df = pd.DataFrame(results)

    return sigma_by_frame, result_df, accel


def save_flatness_graph(accel, result_df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加速度波形
    fig, ax = plt.subplots(figsize=(12, 4))
    times = np.arange(len(accel)) / 10.0

    ax.plot(times, accel, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration Z (G)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "acceleration.png", dpi=180)
    plt.close(fig)

    # σの推移
    fig, ax = plt.subplots(figsize=(12, 4))

    if not result_df.empty:
        ax.step(
            result_df["start_sec"],
            result_df["sigma_mm"],
            where="post",
            linewidth=1.8,
        )

        ax.scatter(
            result_df["start_sec"],
            result_df["sigma_mm"],
            s=20,
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Flatness σ (mm)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "flatness.png", dpi=180)
    plt.close(fig)


# =========================================================
# MCI計算・結果画像
# =========================================================

def calculate_mci(C, D, sigma):
    mci1 = 10 - (
        1.48 * C ** 0.3
        + 0.29 * D ** 0.7
        + 0.47 * sigma ** 0.2
    )

    mci2 = 10 - (
        1.51 * C ** 0.3
        + 0.30 * D ** 0.7
    )

    mci3 = 10 - (
        2.23 * C ** 0.3
    )

    mci4 = 10 - (
        0.54 * D ** 0.7
    )

    values = [mci1, mci2, mci3, mci4]

    return {
        "MCI_1": mci1,
        "MCI_2": mci2,
        "MCI_3": mci3,
        "MCI_4": mci4,
        "MCI": min(values),
    }


def save_mci_graph(mci_rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(mci_rows)

    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(df["frame_id"], df["MCI_1"], label="MCI 1")
    ax.plot(df["frame_id"], df["MCI_2"], label="MCI 2")
    ax.plot(df["frame_id"], df["MCI_3"], label="MCI 3")
    ax.plot(df["frame_id"], df["MCI_4"], label="MCI 4")

    ax.plot(
        df["frame_id"],
        df["MCI"],
        label="Final MCI",
        linewidth=2.5,
        linestyle="--",
    )

    ax.set_xlabel("Frame ID")
    ax.set_ylabel("MCI")
    ax.set_title("MCI results")
    ax.set_ylim(bottom=0, top=10)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "mci_result.png", dpi=180)
    plt.close(fig)

    df.to_csv(
        output_dir / "mci_result.csv",
        index=False,
        encoding="utf-8-sig",
    )


# =========================================================
# セッション処理
# =========================================================

def process_session(session_name, every):
    session_dir = INPUT_DIR / session_name

    video_path = session_dir / "video.mp4"
    sensor_path = session_dir / "sensor_log.csv"

    if not video_path.exists():
        raise FileNotFoundError(f"動画がありません: {video_path}")

    if not sensor_path.exists():
        raise FileNotFoundError(f"センサーログがありません: {sensor_path}")

    output_dir = OUTPUT_DIR / session_name

    crack_dir = output_dir / "01_crack"
    rutting_dir = output_dir / "02_rutting"
    flatness_dir = output_dir / "03_flatness"
    mci_dir = output_dir / "04_mci"

    for directory in (
        crack_dir,
        rutting_dir,
        flatness_dir,
        mci_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"\n===== {session_name} =====")

    # センサーデータ
    sensor_df = pd.read_csv(sensor_path)

    sigma_by_frame, flatness_df, accel = calculate_flatness(
        sensor_df
    )

    save_flatness_graph(
        accel,
        flatness_df,
        flatness_dir,
    )

    # ひび割れモデル
    road_predictor = RoadMaskPredictor(ROAD_MODEL)
    crack_predictor = CrackMaskPredictor(CRACK_MODEL)

    # わだちモデル
    rutting_analyzer = RuttingAnalyzer(
        model_dir=RUTTING_MODEL_DIR,
        checkpoint_dir=RUTTING_CHECKPOINT_DIR,
        output_dir=rutting_dir,
        encoder="vits",
        mode="very_high",
        save_full_diagnostics=True,
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"動画フレーム数: {total_frames}")
    print(f"処理間隔: {every} フレーム")

    mci_rows = []
    frame_id = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_id % every != 0:
                frame_id += 1
                continue

            print(f"処理中: frame {frame_id}")

            filename = f"frame_{frame_id:06d}"

            # -------------------------------------------------
            # 1. ひび割れ
            # -------------------------------------------------

            raw_road_mask = road_predictor.predict_mask(frame)

            road_mask = process_road_mask_simple(
                raw_road_mask
            )

            raw_crack_mask = crack_predictor.predict_mask(frame)

            crack_mask = cv2.bitwise_and(
                raw_crack_mask,
                road_mask,
            )

            C = 0.0

            if np.any(road_mask > 127):
                C = calculate_crack_ratio_bev(
                    road_mask,
                    crack_mask,
                    grid_cols=40,
                    grid_rows=30,
                    cell_px=10,
                )

            save_image(
                crack_dir / f"{filename}_original.png",
                frame,
            )

            save_image(
                crack_dir / f"{filename}_road_mask.png",
                road_mask,
            )

            save_image(
                crack_dir / f"{filename}_crack_mask.png",
                crack_mask,
            )

            save_image(
                crack_dir / f"{filename}_overlay.png",
                make_overlay(frame, road_mask, crack_mask),
            )

            # BEV変換画像
            try:
                bev_road, bev_crack, bev_overlay = make_bev_images(
                    road_mask,
                    crack_mask,
                )

                save_image(
                    crack_dir / f"{filename}_bev_road.png",
                    bev_road,
                )

                save_image(
                    crack_dir / f"{filename}_bev_crack.png",
                    bev_crack,
                )

                save_image(
                    crack_dir / f"{filename}_bev.png",
                    bev_overlay,
                )

            except ValueError:
                print("  BEV変換をスキップ: 道路領域が見つかりません。")

            # -------------------------------------------------
            # 2. わだち候補
            # -------------------------------------------------

            rut_result = rutting_analyzer.calculate(
                frame,
                frame_id,
            )

            # 現状は実測深さがないため D=0
            D = 0.0

            # -------------------------------------------------
            # 3. 平坦性
            # -------------------------------------------------

            sigma = sigma_by_frame.get(frame_id, 0.0)

            # -------------------------------------------------
            # 4. MCI
            # -------------------------------------------------

            mci = calculate_mci(C, D, sigma)

            row = {
                "frame_id": frame_id,
                "C": C,
                "D": D,
                "sigma": sigma,
                **mci,
            }

            mci_rows.append(row)

            print(
                f"  C={C:.2f}% / D={D:.2f} / "
                f"sigma={sigma:.2f} / MCI={mci['MCI']:.2f}"
            )

            frame_id += 1

    finally:
        cap.release()
        rutting_analyzer.close()

    save_mci_graph(mci_rows, mci_dir)

    print(f"保存完了: {output_dir}")


# =========================================================
# 実行
# =========================================================

def main():
    parser = argparse.ArgumentParser(
        description="ポスター用の検出画像を保存する独立スクリプト"
    )

    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="処理するセッション名。省略すると全セッション。",
    )

    parser.add_argument(
        "--every",
        type=int,
        default=DEFAULT_EVERY,
        help="何フレームごとに処理するか。",
    )

    args = parser.parse_args()

    if args.every < 1:
        raise ValueError("--every は1以上にしてください。")

    if not ROAD_MODEL.exists():
        raise FileNotFoundError(f"道路モデルがありません: {ROAD_MODEL}")

    if not CRACK_MODEL.exists():
        raise FileNotFoundError(f"ひび割れモデルがありません: {CRACK_MODEL}")

    if args.session:
        sessions = [args.session]
    else:
        sessions = sorted(
            folder.name
            for folder in INPUT_DIR.iterdir()
            if folder.is_dir()
            and (folder / "video.mp4").exists()
            and (folder / "sensor_log.csv").exists()
        )

    if not sessions:
        print("処理対象のセッションがありません。")
        return

    for session_name in sessions:
        process_session(session_name, args.every)

    print("\nすべての処理が終了しました。")


if __name__ == "__main__":
    main()

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "MCI_data.csv"

GITHUB_REPO_DIR = Path(__file__).resolve().parent / "Github" / "mci_mapping"
MAP_DATA_PATH = GITHUB_REPO_DIR / "map_data.csv"
MAP_GENERATOR_PATH = GITHUB_REPO_DIR / "map_generator.py"

VIDEO_FILENAME = "video.mp4"
SENSOR_FILENAME = "sensor_log.csv"
FRAME_DIRNAME = "frames"

CSV_COLUMNS = [
    "session", "frame_id", "timestamp_unix", "timestamp_iso",
    "latitude", "longitude", "altitude_m", "speed_m_s", "satellites",
    "C", "D", "sigma", "MCI_1", "MCI_2", "MCI_3", "MCI_4", "MCI",
]


def get_float(data, key, default=0.0):
    """数値取得。欠損・不正値はdefaultにする。"""
    try:
        value = data.get(key, default)
        if value is None or value == "":
            return default
        return float(value)
    except (ValueError, TypeError, AttributeError):
        return default


def load_sensor_data(path):
    """センサーCSVをframe_idで管理する。"""
    sensor_data = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                sensor_data[int(row["frame_id"])] = row
            except (ValueError, KeyError, TypeError):
                continue
    return sensor_data


def calculate_mci(C, D, sigma):
    """既存のMCI計算式。式・最小値判定は変更しない。"""
    C = max(0.0, get_float({"value": C}, "value"))
    D = max(0.0, get_float({"value": D}, "value"))
    sigma = max(0.0, get_float({"value": sigma}, "value"))

    mci_1 = 10 - (1.48 * C**0.3 + 0.29 * D**0.7 + 0.47 * sigma**0.2)
    mci_2 = 10 - (1.51 * C**0.3 + 0.30 * D**0.7)
    mci_3 = 10 - (2.23 * C**0.3)
    mci_4 = 10 - (0.54 * D**0.7)
    return mci_1, mci_2, mci_3, mci_4, min(mci_1, mci_2, mci_3, mci_4)


def calculate_flatness_by_frame(sensor_data, frame_count):
    """10フレーム単位で平坦性σを計算し、各フレームへ割り当てる。"""
    from flatness import RoadFlatnessCalculator

    calculator = RoadFlatnessCalculator(sample_rate_hz=10.0)
    sigma_by_frame = {}
    window_size = 10
    default_speed_mps = 4.16

    for start in range(0, frame_count, window_size):
        frame_ids = range(start, min(start + window_size, frame_count))
        accel_z_list = []
        speed_list = []

        for frame_id in frame_ids:
            sensor = sensor_data.get(frame_id, {})
            accel_z_list.append(get_float(sensor, "accel_z_g"))
            speed_list.append(get_float(sensor, "speed_m_s"))

        avg_speed = sum(speed_list) / len(speed_list) if speed_list else default_speed_mps
        if avg_speed <= 0.5:
            avg_speed = default_speed_mps

        result = calculator.calculate_sigma(accel_z_list, speed_mps=avg_speed)
        sigma = result["sigma_mm"]
        for frame_id in frame_ids:
            sigma_by_frame[frame_id] = sigma

    return sigma_by_frame


def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"映像を開けません: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        raise RuntimeError(f"フレーム数を取得できません: {video_path}")
    return count


def save_frame(frame, frame_id, frame_dir):
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frame_dir / f"frame_{frame_id:06d}.jpg"
    if not cv2.imwrite(str(frame_path), frame):
        raise IOError(f"画像保存失敗: {frame_path}")
    return frame_path


def iter_sessions(session_name=None):
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"inputフォルダがありません: {INPUT_DIR}")

    sessions = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if session_name:
        sessions = [p for p in sessions if p.name == session_name]
        if not sessions:
            raise FileNotFoundError(f"指定セッションがありません: {INPUT_DIR / session_name}")
    if not sessions:
        raise FileNotFoundError("input内にセッションフォルダがありません。")
    return sessions


def make_crack_analyzer(session_dir):
    from crack import CrackAnalyzer

    return CrackAnalyzer(
        road_model_path=BASE_DIR / "models" / "road_model.onnx",
        crack_model_path=BASE_DIR / "models" / "crack_model.onnx",
        debug_dir=session_dir / "crack_debug",
    )


def make_rutting_analyzer(session_dir):
    from rutting import RuttingAnalyzer

    return RuttingAnalyzer(
        model_dir=BASE_DIR / "models" / "Depth-Anything-V2",
        output_dir=session_dir / "rutting_debug",
        encoder="vits",
    )


def run_video_test(session_dir, mode):
    """ひび割れまたはわだちだけを実行。MCI・地図・Git更新はしない。"""
    video_path = session_dir / VIDEO_FILENAME
    if not video_path.is_file():
        print(f"[WARN] {session_dir.name}: {VIDEO_FILENAME} がないためスキップ")
        return 0

    if mode == "crack":
        analyzer = make_crack_analyzer(session_dir)
        output_path = session_dir / "crack_test.csv"
        fieldnames = ["session", "frame_id", "C"]
    else:
        analyzer = make_rutting_analyzer(session_dir)
        output_path = session_dir / "rutting_test.csv"
        fieldnames = [
            "session", "frame_id", "D",
            "candidate_percent", "mean_candidate_strength",
            "depth_fall_p95", "depth_rise_p95", "appearance_p95",
        ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"映像を開けません: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed = 0
    try:
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            frame_id = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if mode == "crack":
                    value = analyzer.calculate(frame, frame_id=frame_id)
                    row = {"session": session_dir.name, "frame_id": frame_id, "C": value}
                else:
                    result = analyzer.calculate(frame, frame_id)
                    diagnostics = result.get("diagnostics", {}) if isinstance(result, dict) else {}
                    row = {
                        "session": session_dir.name,
                        "frame_id": frame_id,
                        "D": result.get("D", 0.0),
                        "candidate_percent": result.get("candidate_percent", ""),
                        "mean_candidate_strength": result.get("mean_candidate_strength", ""),
                        "depth_fall_p95": diagnostics.get("depth_fall_p95", ""),
                        "depth_rise_p95": diagnostics.get("depth_rise_p95", ""),
                        "appearance_p95": diagnostics.get("appearance_p95", ""),
                    }
                writer.writerow(row)

                frame_id += 1
                processed += 1
                if frame_id % 100 == 0:
                    print(f"[{mode}] {session_dir.name}: {frame_id}/{total} frames")
    finally:
        cap.release()

    print(f"[{mode}] 完了: {processed} frames")
    print(f"[{mode}] 結果CSV: {output_path}")
    return processed


def run_flatness_test(session_dir):
    """センサーログだけを使い、平坦性のテストCSVを作る。"""
    sensor_path = session_dir / SENSOR_FILENAME
    if not sensor_path.is_file():
        print(f"[WARN] {session_dir.name}: {SENSOR_FILENAME} がないためスキップ")
        return 0

    sensor_data = load_sensor_data(sensor_path)
    if not sensor_data:
        print(f"[WARN] {session_dir.name}: センサーデータがありません")
        return 0

    frame_count = max(sensor_data) + 1
    sigma_by_frame = calculate_flatness_by_frame(sensor_data, frame_count)
    output_path = session_dir / "flatness_test.csv"

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["session", "frame_id", "sigma", "speed_m_s", "accel_z_g"]
        )
        writer.writeheader()
        for frame_id in sorted(sigma_by_frame):
            sensor = sensor_data.get(frame_id, {})
            writer.writerow({
                "session": session_dir.name,
                "frame_id": frame_id,
                "sigma": sigma_by_frame[frame_id],
                "speed_m_s": sensor.get("speed_m_s", ""),
                "accel_z_g": sensor.get("accel_z_g", ""),
            })

    print(f"[flatness] 完了: {len(sigma_by_frame)} frames")
    print(f"[flatness] 結果CSV: {output_path}")
    return len(sigma_by_frame)


def run_git_command(args):
    result = subprocess.run(
        ["git", *args],
        cwd=GITHUB_REPO_DIR,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    if result.returncode != 0:
        raise RuntimeError(f"Gitコマンドに失敗しました: git {' '.join(args)}")
    return result


def publish_to_github():
    """公開対象の地図データとHTMLだけをコミット・プッシュする。"""
    if not (GITHUB_REPO_DIR / ".git").exists():
        raise FileNotFoundError(f"Gitリポジトリが見つかりません: {GITHUB_REPO_DIR}")
    if not MAP_DATA_PATH.exists():
        raise FileNotFoundError(f"map_data.csvがありません: {MAP_DATA_PATH}")

    allowed_paths = {"map_data.csv", "index.html"}
    staged_before = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=GITHUB_REPO_DIR,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    unrelated = [
        path for path in staged_before
        if path not in allowed_paths and not path.startswith("maps/")
    ]
    if unrelated:
        raise RuntimeError(
            "地図更新以外のステージ済み変更があります。先にコミットするかステージ解除してください: "
            + ", ".join(unrelated)
        )

    run_git_command(["add", "--", "map_data.csv", "index.html", "maps"])
    diff = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=GITHUB_REPO_DIR,
        capture_output=True,
    )
    if diff.returncode == 0:
        print("[GIT] 公開ファイルに変更がないため、コミット・プッシュをスキップします。")
        return
    if diff.returncode != 1:
        raise RuntimeError("Gitの変更確認に失敗しました。")

    run_git_command(["commit", "-m", "Update MCI map data"])
    run_git_command(["push", "origin", "main"])
    print("[GIT] GitHubへのプッシュが完了しました。")


def run_map_pipeline():
    """既存のMCI_data.csvから地図だけを再生成する。"""
    if not OUTPUT_PATH.is_file():
        raise FileNotFoundError(f"MCIデータがありません: {OUTPUT_PATH}")
    if not GITHUB_REPO_DIR.exists():
        raise FileNotFoundError(f"GitHubクローン先がありません: {GITHUB_REPO_DIR}")
    if not MAP_GENERATOR_PATH.is_file():
        raise FileNotFoundError(f"map_generator.pyがありません: {MAP_GENERATOR_PATH}")

    print("[MAP] writer.py: map_data.csvを更新")
    import writer as map_writer
    map_writer.run(input_path=OUTPUT_PATH, output_path=MAP_DATA_PATH)

    print("[MAP] map_generator.py: 地図HTML生成")
    subprocess.run(
        [sys.executable, str(MAP_GENERATOR_PATH)],
        cwd=GITHUB_REPO_DIR,
        check=True,
    )

    print("[MAP] 地図生成完了。テストモードのためGitHubにはプッシュしません。")
    print(f"[MAP] HTML: {GITHUB_REPO_DIR / 'index.html'}")


def process_session_all(session_dir, csv_writer):
    """従来の全解析処理。MCI CSVに1フレーム1行で記録する。"""
    video_path = session_dir / VIDEO_FILENAME
    sensor_path = session_dir / SENSOR_FILENAME
    if not video_path.is_file() or not sensor_path.is_file():
        missing = []
        if not video_path.is_file():
            missing.append(VIDEO_FILENAME)
        if not sensor_path.is_file():
            missing.append(SENSOR_FILENAME)
        print(f"[WARN] {session_dir.name}: 必要ファイル不足 ({', '.join(missing)})")
        return 0

    print(f"\n[SESSION] {session_dir.name}")
    sensor_data = load_sensor_data(sensor_path)
    total_frames = get_video_frame_count(video_path)

    # allモードのみ、ひび割れ・わだち両方の解析器を生成する。
    crack_analyzer = make_crack_analyzer(session_dir)
    rutting_analyzer = make_rutting_analyzer(session_dir)
    sigma_by_frame = calculate_flatness_by_frame(sensor_data, total_frames)
    print("[INFO] Flatness calculation completed")

    frame_dir = session_dir / FRAME_DIRNAME
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("frame_*"):
        if old_frame.is_file():
            old_frame.unlink()

    cap = cv2.VideoCapture(str(video_path))
    frame_id = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            save_frame(frame, frame_id, frame_dir)
            sensor = sensor_data.get(frame_id, {})
            rutting_result = rutting_analyzer.calculate(frame, frame_id)
            C = crack_analyzer.calculate(frame, frame_id=frame_id)
            D = rutting_result.get("D", 0.0)
            sigma = sigma_by_frame.get(frame_id, 0.0)

            mci_1, mci_2, mci_3, mci_4, mci = calculate_mci(C, D, sigma)
            csv_writer.writerow({
                "session": session_dir.name,
                "frame_id": frame_id,
                "timestamp_unix": sensor.get("timestamp_unix", ""),
                "timestamp_iso": sensor.get("timestamp_iso", ""),
                "latitude": sensor.get("latitude", ""),
                "longitude": sensor.get("longitude", ""),
                "altitude_m": sensor.get("altitude_m", ""),
                "speed_m_s": sensor.get("speed_m_s", ""),
                "satellites": sensor.get("satellites", ""),
                "C": C, "D": D, "sigma": sigma,
                "MCI_1": mci_1, "MCI_2": mci_2,
                "MCI_3": mci_3, "MCI_4": mci_4, "MCI": mci,
            })

            frame_id += 1
            if frame_id % 100 == 0:
                print(f"[INFO] {session_dir.name}: {frame_id}/{total_frames} frames")
    finally:
        cap.release()

    print(f"[INFO] {session_dir.name}: {frame_id} frames completed")
    return frame_id


def run_all(session_name=None):
    if not GITHUB_REPO_DIR.exists():
        raise FileNotFoundError(f"GitHubクローン先がありません: {GITHUB_REPO_DIR}")
    if not MAP_GENERATOR_PATH.is_file():
        raise FileNotFoundError(f"map_generator.pyがありません: {MAP_GENERATOR_PATH}")

    sessions = iter_sessions(session_name)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    processed_sessions = 0
    skipped_sessions = 0

    # allモードでは従来どおり、実行開始時にMCI CSVを上書きする。
    with open(OUTPUT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        csv_writer.writeheader()
        for session_dir in sessions:
            count = process_session_all(session_dir, csv_writer)
            if count:
                processed_sessions += 1
                total_frames += count
            else:
                skipped_sessions += 1

    if not processed_sessions:
        raise RuntimeError("処理できたセッションがありません。MCI_data.csvはヘッダーのみです。")

    print(f"[MCI] sessions={processed_sessions}, skipped={skipped_sessions}, frames={total_frames}")
    print(f"[MCI] CSV: {OUTPUT_PATH}")

    import writer as map_writer
    print("[MAP] map_data.csvを更新")
    map_writer.run(input_path=OUTPUT_PATH, output_path=MAP_DATA_PATH)

    print("[MAP] 地図HTMLを生成")
    subprocess.run(
        [sys.executable, str(MAP_GENERATOR_PATH)],
        cwd=GITHUB_REPO_DIR,
        check=True,
    )

    print("[GIT] GitHubへの更新")
    publish_to_github()
    print("[DONE] Pipeline + Map + GitHub Update Completed")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MCI pipeline: run all modules or test one module independently."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "crack", "rutting", "flatness", "map"],
        default="all",
        help="実行モード（既定値: all）",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="対象セッション名（例: session01）。省略時は全セッション。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("================================")
    print(f" MCI Pipeline Start (mode={args.mode})")
    print("================================")

    if args.mode == "map":
        if args.session:
            print("[WARN] mapモードでは--sessionは使用しません。")
        run_map_pipeline()
        return

    sessions = iter_sessions(args.session)

    if args.mode == "all":
        run_all(args.session)
        return

    total = 0
    for session_dir in sessions:
        print(f"\n[SESSION] {session_dir.name}")
        if args.mode in ("crack", "rutting"):
            total += run_video_test(session_dir, args.mode)
        elif args.mode == "flatness":
            total += run_flatness_test(session_dir)

    print("================================")
    print(f" Test completed: mode={args.mode}, processed={total}")
    print(" ※テストモードではMCI_data.csv・地図・GitHubを更新しません。")
    print("================================")


if __name__ == "__main__":
    main()

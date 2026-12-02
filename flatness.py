import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class RoadFlatnessCalculator:
    """
    加速度(Z軸: G単位)とGPS速度(m/s)から、MCI用の平坦性 σ (mm) を算出するクラス
    """
    def __init__(self, sample_rate_hz=10.0, min_speed_mps=0.5):
        self.sample_rate_hz = sample_rate_hz
        self.min_speed_mps = min_speed_mps

    def calculate_sigma(self, accel_z_list, speed_mps=4.16):
        data = np.array(accel_z_list, dtype=float)
        
        if len(data) < 2:
            return {'sigma_mm': 0.0, 'is_valid': False, 'stuck_ratio': 1.0}

        # 1. 差分 (ΔG) 算出
        diffs_g = np.diff(data)

        # 2. 固着率判定
        stuck_mask = np.abs(diffs_g) < 1e-4
        stuck_ratio = float(np.mean(stuck_mask))

        # 3. 衝撃度 (RMS + Peak)
        abs_diffs = np.abs(diffs_g)
        rms_diff = np.sqrt(np.mean(diffs_g ** 2))
        max_impact = np.max(abs_diffs) if len(abs_diffs) > 0 else 0.0
        impact_score = rms_diff + 0.2 * max_impact

        # 4. 速度補正（時速0km/h等で極端な値にならないよう下限処理）
        v_eff = max(speed_mps, self.min_speed_mps)
        v_ref = 4.17  # 15km/h (4.17m/s)
        speed_factor = np.sqrt(v_ref / v_eff)

        # 5. 平坦性 σ (mm) 算出
        sigma_mm = impact_score * speed_factor * 2.2
        sigma_mm = float(np.clip(sigma_mm, 0.0, 12.0))

        return {
            'sigma_mm': round(sigma_mm, 2),
            'stuck_ratio': round(stuck_ratio, 2),
            'is_valid': stuck_ratio < 0.85
        }

def plot_single_session_flatness(session_name, raw_accel_data, session_summary_df, output_image_path):
    """
    文字要素（タイトル・軸ラベル・凡例・テキスト注釈）を排除した視覚波形のみの描画関数
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # 1. 上段: 生のZ軸加速度
    times_raw = [pt['time_sec'] for pt in raw_accel_data]
    accel_raw = [pt['accel_z'] for pt in raw_accel_data]
    
    ax1.plot(times_raw, accel_raw, color='#1f77b4', linewidth=1.2, alpha=0.85)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 2. 下段: 区間ごとの平坦性 σ (mm)
    valid_df = session_summary_df[session_summary_df['is_valid'] == True]
    invalid_df = session_summary_df[session_summary_df['is_valid'] == False]

    ax2.step(session_summary_df['session_start_sec'], session_summary_df['sigma_mm'], where='post', color='#ff7f0e', linewidth=2.0)
    ax2.scatter(valid_df['session_start_sec'], valid_df['sigma_mm'], color='#2ca02c', s=30, zorder=3)

    if not invalid_df.empty:
        ax2.scatter(invalid_df['session_start_sec'], invalid_df['sigma_mm'], color='#d62728', marker='x', s=45, zorder=4)

    # 基準線（線のみ、文字なし）
    ax2.axhline(y=2.4, color='orange', linestyle=':', alpha=0.7)
    ax2.axhline(y=4.5, color='red', linestyle=':', alpha=0.7)

    max_sigma = session_summary_df['sigma_mm'].max() if not session_summary_df.empty else 5.0
    ax2.set_ylim(0, max(6.0, max_sigma * 1.2))
    ax2.grid(True, linestyle='--', alpha=0.5)

    # 目盛り（目盛り線自体を残し、数値ラベルも消したい場合は tick_params で消去可能）
    # ax1.tick_params(labelbottom=False, labelleft=False)
    # ax2.tick_params(labelbottom=False, labelleft=False)

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=180)
    plt.close()


def process_all_sessions(log_dir_name="log", target_csv_name="sensor_log.csv", window_size=10, default_speed_mps=4.16):
    """
    log フォルダ配下の全セッションを自動探索し、各セッションフォルダ内に個別グラフを出力
    """
    base_dir = Path(__file__).parent / log_dir_name

    if not base_dir.exists():
        print(f"エラー: ログフォルダ '{base_dir}' が見つかりません。")
        return

    session_folders = sorted([f for f in base_dir.iterdir() if f.is_dir()])

    if not session_folders:
        print(f"'{log_dir_name}' 内にサブフォルダが見つかりませんでした。")
        return

    print(f"検出されたセッション数: {len(session_folders)}\n" + "="*60)

    calc = RoadFlatnessCalculator(sample_rate_hz=10.0)
    all_session_results = []
    total_elapsed_sec = 0.0

    for session_folder in session_folders:
        session_name = session_folder.name
        
        csv_file = session_folder / target_csv_name
        if not csv_file.exists():
            csv_candidates = list(session_folder.glob("*.csv"))
            if csv_candidates:
                csv_file = csv_candidates[0]
            else:
                print(f"スキップ: [{session_name}] 内にCSVファイルが存在しません。")
                continue

        try:
            df_raw = pd.read_csv(csv_file)
            
            if 'accel_z_g' in df_raw.columns:
                accel_series = df_raw['accel_z_g'].values
            elif 'accel_z' in df_raw.columns:
                accel_series = df_raw['accel_z'].values
            else:
                accel_series = df_raw.iloc[:, 5].values

            if 'speed_m_s' in df_raw.columns:
                speed_series = df_raw['speed_m_s'].values
            else:
                speed_series = None

        except Exception as e:
            print(f"読み込みエラー [{session_name}]: {e}")
            continue

        num_samples = len(accel_series)
        session_results = []
        session_raw_accel = []

        # 該当セッション単体の生加速度データ（0sからスタート）
        for idx, val in enumerate(accel_series):
            session_raw_accel.append({'time_sec': idx / 10.0, 'accel_z': val})

        # 10サンプル（1秒）ごとにウィンドウ処理
        for i in range(0, num_samples - window_size + 1, window_size):
            chunk_accel = accel_series[i : i + window_size]
            
            if speed_series is not None:
                chunk_speed = np.mean(speed_series[i : i + window_size])
                speed_mps = chunk_speed if chunk_speed > 0.5 else default_speed_mps
            else:
                speed_mps = default_speed_mps

            res = calc.calculate_sigma(chunk_accel, speed_mps=speed_mps)

            start_sec = i / 10.0
            end_sec = (i + window_size) / 10.0
            
            global_start_sec = total_elapsed_sec + start_sec
            global_end_sec = total_elapsed_sec + end_sec

            row_data = {
                'session_name': session_name,
                'session_start_sec': start_sec,
                'session_end_sec': end_sec,
                'global_start_sec': round(global_start_sec, 1),
                'global_end_sec': round(global_end_sec, 1),
                'time_range': f"{global_start_sec:.1f}s - {global_end_sec:.1f}s",
                'sigma_mm': res['sigma_mm'],
                'stuck_ratio': res['stuck_ratio'],
                'is_valid': res['is_valid']
            }
            
            session_results.append(row_data)
            all_session_results.append(row_data)

        # 個別セッション結果の CSV 保存
        df_session = pd.DataFrame(session_results)
        session_out_csv = session_folder / "flatness_result.csv"
        df_session.to_csv(session_out_csv, index=False)

        # ★ 各セッションフォルダ内に個別のグラフ画像（flatness_chart.png）を出力
        session_out_png = session_folder / "flatness_chart.png"
        plot_single_session_flatness(session_name, session_raw_accel, df_session, session_out_png)

        session_duration = num_samples / 10.0
        total_elapsed_sec += session_duration

        print(f"完了: [{session_name}] ({session_duration:.1f}s) -> 保存: CSV & flatness_chart.png")

    # 全セッション統合データCSVを log/ 直下に保存
    if all_session_results:
        df_all = pd.DataFrame(all_session_results)
        all_out_path = base_dir / "all_sessions_flatness_summary.csv"
        df_all.to_csv(all_out_path, index=False)
        print("="*60)
        print(f"全セッション完了！ 総合結果CSVを保存しました:\n -> {all_out_path}")


if __name__ == "__main__":
    process_all_sessions(
        log_dir_name="log",
        target_csv_name="sensor_log.csv",
        window_size=10,
        default_speed_mps=4.16
    )
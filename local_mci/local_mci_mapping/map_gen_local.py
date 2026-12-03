from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
MAP_ROOT = ROOT
CONFIG_FILE = MAP_ROOT / "config" / "cities.json"
MASTER_CSV = MAP_ROOT / "map_data.csv"
OUTPUT_DIR = MAP_ROOT / "local_maps"
INDEX_FILE = MAP_ROOT / "local_maps" / "index.html"

MCI_COLORS = [
    {"min": None, "max": 3.0, "color": "#d73027", "label": "MCI 3未満", "status": "状態が悪い"},
    {"min": 3.0, "max": 4.0, "color": "#fc8d59", "label": "MCI 3以上〜4未満", "status": "やや悪い"},
    {"min": 4.0, "max": 5.0, "color": "#fee08b", "label": "MCI 4以上〜5未満", "status": "中程度"},
    {"min": 5.0, "max": 7.0, "color": "#91cf60", "label": "MCI 5以上〜7未満", "status": "比較的良好"},
    {"min": 7.0, "max": None, "color": "#1a9850", "label": "MCI 7以上", "status": "良好"},
]

STYLE_URLS = {
    "alidade_smooth": "https://tiles.stadiamaps.com/styles/alidade_smooth.json",
    "positron": "https://tiles.openfreemap.org/styles/positron",
}


def load_config() -> dict:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"設定ファイルがありません: {CONFIG_FILE}")
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    config.setdefault("grid_size_m", 10.0)
    config.setdefault("projected_crs", "EPSG:6677")
    config.setdefault("map_style", "alidade_smooth")
    config.setdefault("cities", [])
    if config["map_style"] not in STYLE_URLS:
        raise ValueError(f"未対応のmap_styleです: {config['map_style']}")
    return config


def validate_city(city: dict) -> None:
    required = ["id", "name", "min_lat", "max_lat", "min_lon", "max_lon"]
    missing = [key for key in required if key not in city]
    if missing:
        raise ValueError(f"市設定に必要な項目がありません: {missing} / {city}")

    if not (-90 <= float(city["min_lat"]) < float(city["max_lat"]) <= 90):
        raise ValueError(f"緯度範囲が不正です: {city['name']}")
    if not (-180 <= float(city["min_lon"]) < float(city["max_lon"]) <= 180):
        raise ValueError(f"経度範囲が不正です: {city['name']}")


def classify_mci(value: float) -> dict:
    for item in MCI_COLORS:
        if (item["min"] is None or value >= item["min"]) and (
            item["max"] is None or value < item["max"]
        ):
            return item
    return MCI_COLORS[-1]


def projected_city_extent(city: dict, transformer: Transformer) -> tuple[float, float, float, float]:
    corners_lon = [
        float(city["min_lon"]), float(city["max_lon"]),
        float(city["max_lon"]), float(city["min_lon"])
    ]
    corners_lat = [
        float(city["min_lat"]), float(city["min_lat"]),
        float(city["max_lat"]), float(city["max_lat"])
    ]
    xs, ys = transformer.transform(corners_lon, corners_lat)
    return min(xs), min(ys), max(xs), max(ys)


def grid_polygon(gx: int, gy: int, grid_size: float, transformer: Transformer) -> list:
    x0, y0 = gx * grid_size, gy * grid_size
    x1, y1 = x0 + grid_size, y0 + grid_size
    xs = [x0, x1, x1, x0, x0]
    ys = [y0, y0, y1, y1, y0]
    lons, lats = transformer.transform(xs, ys)
    return [[[round(lon, 7), round(lat, 7)] for lon, lat in zip(lons, lats)]]


def build_features(df_city: pd.DataFrame, grid_size: float, transformer: Transformer) -> list:
    features = []
    for idx, row in enumerate(df_city.itertuples(index=False)):
        gx, gy = int(row.grid_x), int(row.grid_y)
        mci = float(row.mci_avg)
        rank = classify_mci(mci)
        features.append({
            "type": "Feature",
            "id": idx,
            "geometry": {
                "type": "Polygon",
                "coordinates": grid_polygon(gx, gy, grid_size, transformer),
            },
            "properties": {
                "grid_id": f"{gx}_{gy}",
                "mci": round(mci, 3),
                "count": int(row.count),
                "last_timestamp": str(row.last_timestamp),
                "color": rank["color"],
                "label": rank["label"],
                "status": rank["status"],
            },
        })
    return features


def make_map_html(city: dict, features: list, avg_mci: float | None,
                  grid_size: float, style_url: str) -> str:
    city_name = html.escape(str(city["name"]))
    geojson = json.dumps(
        {"type": "FeatureCollection", "features": features},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # city bounds in MapLibre order: southwest, northeast
    bounds = [
        [float(city["min_lon"]), float(city["min_lat"])],
        [float(city["max_lon"]), float(city["max_lat"])],
    ]
    center = [
        (float(city["min_lon"]) + float(city["max_lon"])) / 2,
        (float(city["min_lat"]) + float(city["max_lat"])) / 2,
    ]
    avg_text = f"{avg_mci:.2f}" if avg_mci is not None else "—"
    legend_html = "\n".join(
        f'<div class="legend-row"><span class="swatch" style="background:{item["color"]}"></span>'
        f'<span>{item["label"]}</span></div>'
        for item in MCI_COLORS
    )

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{city_name} | MCI路面状態マップ</title>
<link href="https://unpkg.com/maplibre-gl@5/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://unpkg.com/maplibre-gl@5/dist/maplibre-gl.js"></script>
<style>
html,body{{margin:0;width:100%;height:100%;font-family:system-ui,"Noto Sans JP",sans-serif;color:#263238}}
#map{{position:absolute;inset:0}}
.panel{{position:absolute;z-index:2;top:16px;left:16px;width:270px;max-width:calc(100vw - 64px);
background:rgba(255,255,255,.94);backdrop-filter:blur(8px);border:1px solid #d9e0e4;
border-radius:12px;padding:16px;box-shadow:0 4px 18px rgba(20,35,45,.14)}}
.back{{color:#526b7a;text-decoration:none;font-size:12px}}
h1{{font-size:19px;margin:10px 0 12px}}
.kpi{{display:flex;gap:10px;margin-bottom:14px}}
.kpi div{{flex:1;background:#f3f6f7;border-radius:8px;padding:9px}}
.kpi small{{display:block;color:#657780;font-size:11px}}
.kpi strong{{font-size:18px}}
.legend-title{{font-size:12px;font-weight:700;margin:12px 0 7px}}
.legend-row{{display:flex;align-items:center;gap:8px;font-size:12px;margin:6px 0}}
.swatch{{width:13px;height:13px;border-radius:3px;display:inline-block;flex:none}}
.note{{font-size:11px;color:#687980;line-height:1.5;margin-top:12px}}
.empty{{font-size:12px;color:#687980;background:#f3f6f7;padding:9px;border-radius:8px}}
@media(max-width:650px){{.panel{{top:8px;left:8px;padding:12px;width:230px}}h1{{font-size:16px}}}}
</style>
</head>
<body>
<div id="map"></div>
<aside class="panel">
  <a class="back" href="../index.html">← 市区町村一覧へ戻る</a>
  <h1>{city_name}</h1>
  <div class="kpi">
    <div><small>計測グリッド</small><strong>{len(features):,}</strong></div>
    <div><small>計測グリッド平均MCI</small><strong>{avg_text}</strong></div>
  </div>
  <div class="legend-title">MCI評価</div>
  {legend_html}
  {"<p class='empty'>この範囲には計測データがありません。</p>" if not features else ""}
  <p class="note">1グリッド = {grid_size:g}m × {grid_size:g}m<br>
  グリッド内の複数計測値は算術平均です。未計測グリッドは透明です。</p>
</aside>
<script>
const data = {geojson};
const map = new maplibregl.Map({{
  container: "map",
  style: {json.dumps(style_url)},
  center: {json.dumps(center)},
  zoom: 12,
  maxBounds: {json.dumps(bounds)}
}});
map.addControl(new maplibregl.NavigationControl(), "top-right");
map.addControl(new maplibregl.ScaleControl({{unit:"metric"}}), "bottom-right");
map.on("load", () => {{
  map.fitBounds({json.dumps(bounds)}, {{padding: 24, duration: 0}});
  map.addSource("mci-grid", {{type:"geojson", data}});
  map.addLayer({{
    id:"mci-fill", type:"fill", source:"mci-grid",
    paint:{{"fill-color":["get","color"],"fill-opacity":0.68}}
  }});
  map.addLayer({{
    id:"mci-outline", type:"line", source:"mci-grid",
    paint:{{"line-color":"#53636b","line-width":["interpolate",["linear"],["zoom"],12,0,16,0.7],
            "line-opacity":0.38}}
  }});
  map.on("click","mci-fill",(event)=>{{
    const p=event.features[0].properties;
    const content = `<div style="font:13px/1.6 system-ui">
      <b>${{p.label}}</b><br>
      MCI平均値：<b>${{Number(p.mci).toFixed(3)}}</b><br>
      計測件数：${{p.count}}件<br>
      最終計測：${{p.last_timestamp || "不明"}}<br>
      グリッドID：${{p.grid_id}}
    </div>`;
    new maplibregl.Popup().setLngLat(event.lngLat).setHTML(content).addTo(map);
  }});
  map.on("mouseenter","mci-fill",()=>map.getCanvas().style.cursor="pointer");
  map.on("mouseleave","mci-fill",()=>map.getCanvas().style.cursor="");
}});
</script>
</body>
</html>"""


def make_index_html(city_cards: list, total_grids: int, overall_avg: float | None) -> str:
    cards = []
    for item in city_cards:
        avg = f'{item["avg_mci"]:.2f}' if item["avg_mci"] is not None else "—"
        cards.append(f"""
<a class="card" href="{html.escape(item['filename'])}">
  <h2>{html.escape(item['name'])}</h2>
  <div class="stats"><span>計測グリッド</span><b>{item['grid_count']:,}</b></div>
  <div class="stats"><span>平均MCI</span><b>{avg}</b></div>
  <span class="open">地図を開く →</span>
</a>""")
    cards_html = "\n".join(cards) if cards else '<p class="empty">config/cities.json に市区町村の範囲を登録してください。</p>'
    overall = f"{overall_avg:.2f}" if overall_avg is not None else "—"
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MCI 路面状態マップ</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f6;color:#263238;font-family:system-ui,"Noto Sans JP",sans-serif}}
main{{max-width:1100px;margin:auto;padding:42px 24px}}
header{{padding-bottom:22px;border-bottom:1px solid #dce3e6;margin-bottom:26px}}
h1{{font-size:25px;margin:0 0 8px}}header p{{color:#60727b;font-size:13px;margin:0}}
.summary{{display:flex;gap:12px;margin-top:20px;flex-wrap:wrap}}
.summary div{{background:white;border:1px solid #dce3e6;border-radius:9px;padding:10px 14px;min-width:130px}}
.summary small{{display:block;color:#718087;font-size:11px}}.summary b{{font-size:19px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}}
.card{{background:white;border:1px solid #dce3e6;border-radius:12px;padding:20px;text-decoration:none;color:inherit;
box-shadow:0 2px 7px rgba(20,40,50,.04);transition:.15s}}
.card:hover{{transform:translateY(-2px);border-color:#9eafb6;box-shadow:0 8px 18px rgba(20,40,50,.08)}}
.card h2{{font-size:18px;margin:0 0 18px}}.stats{{display:flex;justify-content:space-between;font-size:13px;margin:8px 0;color:#60727b}}
.stats b{{color:#263238}}.open{{display:block;border-top:1px solid #edf0f1;padding-top:12px;margin-top:16px;color:#496775;font-size:13px;font-weight:650}}
.empty{{color:#60727b;background:white;border:1px dashed #b9c6cb;padding:18px;border-radius:10px}}
</style></head><body><main>
<header><h1>MCI 路面性状モニタリングシステム</h1>
<p>市区町村ごとの道路状態マップを表示します。</p>
<div class="summary">
<div><small>対象エリア数</small><b>{len(city_cards)}</b></div>
<div><small>計測グリッド総数</small><b>{total_grids:,}</b></div>
<div><small>全体平均MCI</small><b>{overall}</b></div>
</div></header>
<section class="grid">{cards_html}</section>
</main></body></html>"""


def generate(master_csv: str | Path | None = None, output_dir: str | Path | None = None,
             index_path: str | Path | None = None) -> None:
    config = load_config()
    cities = config["cities"]
    grid_size = float(config["grid_size_m"])
    source_crs = config.get("projected_crs", "EPSG:6677")
    style_url = STYLE_URLS[config["map_style"]]

    master_csv = Path(master_csv) if master_csv is not None else MASTER_CSV
    if not master_csv.is_absolute():
        master_csv = ROOT / master_csv
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    index_path = Path(index_path) if index_path is not None else INDEX_FILE
    if not index_path.is_absolute():
        index_path = ROOT / index_path

    if not master_csv.exists():
        raise FileNotFoundError(
            f"集計CSVがありません: {master_csv}\n先に writer_local.py を実行してください。"
        )

    df = pd.read_csv(master_csv)
    required_cols = {"grid_x", "grid_y", "mci_avg", "count", "last_timestamp"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"map_data.csvに必要な列がありません: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    to_projected = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)

    city_cards = []
    all_city_values = []
    total_grids = 0

    for city in cities:
        validate_city(city)
        min_x, min_y, max_x, max_y = projected_city_extent(city, to_projected)

        # グリッド中心が市の指定矩形内にある計測グリッドのみ表示する。
        centers_x = (df["grid_x"].astype(float) + 0.5) * grid_size
        centers_y = (df["grid_y"].astype(float) + 0.5) * grid_size
        mask = (
            (centers_x >= min_x) & (centers_x <= max_x)
            & (centers_y >= min_y) & (centers_y <= max_y)
        )
        df_city = df.loc[mask].copy()

        features = build_features(df_city, grid_size, to_wgs84)
        avg_mci = float(df_city["mci_avg"].mean()) if not df_city.empty else None
        if avg_mci is not None:
            all_city_values.extend(
                zip(df_city["mci_avg"].astype(float), df_city["count"].astype(int))
            )

        filename = f"map_{city['id']}.html"
        (output_dir / filename).write_text(
            make_map_html(city, features, avg_mci, grid_size, style_url),
            encoding="utf-8"
        )
        city_cards.append({
            "id": city["id"],
            "name": city["name"],
            "filename": f"maps/{filename}",
            "grid_count": len(df_city),
            "avg_mci": avg_mci,
        })
        total_grids += len(df_city)
        print(f"[MAP] {city['name']}: {len(df_city):,} グリッド -> {filename}")

    # 全体平均はグリッド平均を計測件数で加重して算出
    weight_sum = sum(count for _, count in all_city_values)
    overall_avg = (
        sum(value * count for value, count in all_city_values) / weight_sum
        if weight_sum else None
    )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        make_index_html(city_cards, total_grids, overall_avg),
        encoding="utf-8"
    )
    print(f"[DONE] {len(city_cards)} 市区町村の地図を {output_dir} に、index.htmlを {index_path} に生成しました。")


def main() -> None:
    generate()


if __name__ == "__main__":
    main()

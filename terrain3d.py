"""
terrain3d.py - V-World 로컬 DEM 기반 인터랙티브 3D 지형도 시각화

사용법:
    python terrain3d.py --lat 37.5665 --lon 126.9780 --radius 5
    python terrain3d.py --lat 37.5665 --lon 126.9780 --radius 5 --satellite --api-key YOUR_KEY
    python terrain3d.py   (인터랙티브 모드)
"""

import argparse
import math
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as warp_transform
from rasterio.transform import rowcol, xy
import plotly.graph_objects as go

DEM_PATH = Path(__file__).parent / "한반도90m_GRS80.img"
VWORLD_TILE_URL = "https://api.vworld.kr/req/wmts/1.0.0/{key}/Satellite/{z}/{y}/{x}.jpeg"
MAX_GRID_SIZE = 500
TILE_SIZE = 256
DEFAULT_RADIUS_KM = 5
DEFAULT_ZOOM = 14


def parse_args():
    parser = argparse.ArgumentParser(
        description="한반도 3D 지형도 시각화 (V-World DEM + 위성영상)"
    )
    parser.add_argument("--lat", type=float, help="위도 (WGS84)")
    parser.add_argument("--lon", type=float, help="경도 (WGS84)")
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS_KM,
                        help=f"반경 km (기본값: {DEFAULT_RADIUS_KM})")
    parser.add_argument("--satellite", action="store_true",
                        help="V-World 위성영상 오버레이")
    parser.add_argument("--api-key", type=str, default=None,
                        help="V-World API 인증키 (--satellite 사용시 필수)")
    parser.add_argument("--dem", type=str, default=str(DEM_PATH),
                        help="DEM 파일 경로")
    parser.add_argument("--zoom", type=int, default=DEFAULT_ZOOM,
                        help=f"위성영상 줌 레벨 (기본값: {DEFAULT_ZOOM})")
    parser.add_argument("--max-grid", type=int, default=MAX_GRID_SIZE,
                        help=f"최대 격자 크기 (기본값: {MAX_GRID_SIZE})")
    parser.add_argument("--z-exag", type=float, default=1.5,
                        help="Z축 과장 비율 (기본값: 1.5)")
    parser.add_argument("--output", type=str, default=None,
                        help="HTML 파일로 저장 (지정하지 않으면 브라우저에서 열림)")
    return parser.parse_args()


def extract_dem_window(dem_path, lat, lon, radius_m, max_grid=500):
    """
    지정된 위도/경도 주변의 DEM 고도 데이터를 추출한다.

    Returns:
        elevation: 2D numpy array (float32), nodata는 NaN
        lat_grid:  2D numpy array 위도 격자 (WGS84)
        lon_grid:  2D numpy array 경도 격자 (WGS84)
        bounds_wgs84: (lat_min, lon_min, lat_max, lon_max) 튜플
    """
    with rasterio.open(dem_path) as src:
        # 1. WGS84 좌표를 래스터 CRS로 변환
        xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
        cx, cy = xs[0], ys[0]

        # 2. 래스터 CRS 공간에서 바운딩 박스 계산 (미터 단위)
        xmin, xmax = cx - radius_m, cx + radius_m
        ymin, ymax = cy - radius_m, cy + radius_m

        # 3. 픽셀 좌표로 변환
        row_min, col_min = rowcol(src.transform, xmin, ymax)
        row_max, col_max = rowcol(src.transform, xmax, ymin)

        # 4. 유효 범위로 클램핑
        row_min = max(0, int(row_min))
        col_min = max(0, int(col_min))
        row_max = min(src.height, int(row_max))
        col_max = min(src.width, int(col_max))

        if row_max <= row_min or col_max <= col_min:
            raise ValueError(
                f"좌표 ({lat}, {lon})의 반경 {radius_m}m 영역이 "
                f"DEM 커버리지 밖에 있습니다."
            )

        # 5. 필요한 영역만 읽기
        window = Window.from_slices((row_min, row_max), (col_min, col_max))
        elevation = src.read(1, window=window).astype(np.float32)

        # 6. 격자가 너무 크면 다운샘플링
        h, w = elevation.shape
        step = max(1, h // max_grid, w // max_grid)
        if step > 1:
            elevation = elevation[::step, ::step]
            print(f"  다운샘플링: {h}x{w} -> {elevation.shape[0]}x{elevation.shape[1]} (step={step})")

        # 7. nodata를 NaN으로 변환
        if src.nodata is not None:
            elevation[elevation == src.nodata] = np.nan

        # 8. 위도/경도 격자 생성
        actual_rows = np.arange(row_min, row_max, step)
        actual_cols = np.arange(col_min, col_max, step)

        crs_xs = np.array([xy(src.transform, row_min, c)[0] for c in actual_cols])
        crs_ys = np.array([xy(src.transform, r, col_min)[1] for r in actual_rows])

        crs_x_grid, crs_y_grid = np.meshgrid(crs_xs, crs_ys)

        # 9. WGS84로 변환
        flat_x = crs_x_grid.flatten().tolist()
        flat_y = crs_y_grid.flatten().tolist()
        lons, lats = warp_transform(src.crs, "EPSG:4326", flat_x, flat_y)

        lon_grid = np.array(lons).reshape(elevation.shape)
        lat_grid = np.array(lats).reshape(elevation.shape)

        bounds_wgs84 = (lat_grid.min(), lon_grid.min(), lat_grid.max(), lon_grid.max())

        return elevation, lat_grid, lon_grid, bounds_wgs84


def lat_lon_to_tile(lat, lon, zoom):
    """WGS84 좌표를 Google/XYZ 타일 좌표로 변환."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds(x, y, zoom):
    """타일의 WGS84 바운딩 박스 반환 (lat_min, lon_min, lat_max, lon_max)."""
    n = 2 ** zoom
    lon_min = x / n * 360.0 - 180.0
    lon_max = (x + 1) / n * 360.0 - 180.0
    lat_max = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    lat_min = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return lat_min, lon_min, lat_max, lon_max


def fetch_satellite_tiles(api_key, bounds_wgs84, zoom):
    """
    V-World WMTS에서 위성영상 타일을 받아 합성 이미지 반환.

    Returns:
        PIL.Image.Image: DEM 범위에 맞게 크롭된 위성영상
    """
    import requests
    from PIL import Image

    lat_min, lon_min, lat_max, lon_max = bounds_wgs84

    # 타일 범위 계산
    x_min, y_min = lat_lon_to_tile(lat_max, lon_min, zoom)  # 좌상단
    x_max, y_max = lat_lon_to_tile(lat_min, lon_max, zoom)  # 우하단

    num_tiles_x = x_max - x_min + 1
    num_tiles_y = y_max - y_min + 1
    total_tiles = num_tiles_x * num_tiles_y

    print(f"  위성영상 타일 다운로드: {total_tiles}개 ({num_tiles_x}x{num_tiles_y}), zoom={zoom}")

    # 병렬 다운로드
    tile_images = {}
    failed_tiles = []

    def download_tile(tx, ty):
        url = VWORLD_TILE_URL.format(key=api_key, z=zoom, y=ty, x=tx)
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return (tx, ty), Image.open(BytesIO(resp.content)).convert("RGB")

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}
        for tx in range(x_min, x_max + 1):
            for ty in range(y_min, y_max + 1):
                f = executor.submit(download_tile, tx, ty)
                futures[f] = (tx, ty)

        for future in as_completed(futures):
            tx, ty = futures[future]
            try:
                (tx, ty), img = future.result()
                tile_images[(tx, ty)] = img
            except Exception as e:
                failed_tiles.append((tx, ty))
                print(f"  경고: 타일 ({tx},{ty}) 다운로드 실패: {e}")

    if failed_tiles:
        print(f"  {len(failed_tiles)}개 타일 실패, 회색으로 대체")

    # 타일 합성
    composite_w = num_tiles_x * TILE_SIZE
    composite_h = num_tiles_y * TILE_SIZE
    composite = Image.new("RGB", (composite_w, composite_h), (128, 128, 128))

    for tx in range(x_min, x_max + 1):
        for ty in range(y_min, y_max + 1):
            if (tx, ty) in tile_images:
                px = (tx - x_min) * TILE_SIZE
                py = (ty - y_min) * TILE_SIZE
                composite.paste(tile_images[(tx, ty)], (px, py))

    # DEM 범위에 맞게 크롭
    grid_lat_min, grid_lon_min, _, _ = tile_bounds(x_min, y_max, zoom)
    _, _, grid_lat_max, grid_lon_max = tile_bounds(x_max, y_min, zoom)

    lon_span = grid_lon_max - grid_lon_min
    lat_span = grid_lat_max - grid_lat_min

    if lon_span > 0 and lat_span > 0:
        px_left = int((lon_min - grid_lon_min) / lon_span * composite_w)
        px_right = int((lon_max - grid_lon_min) / lon_span * composite_w)
        px_top = int((grid_lat_max - lat_max) / lat_span * composite_h)
        px_bottom = int((grid_lat_max - lat_min) / lat_span * composite_h)

        px_left = max(0, px_left)
        px_top = max(0, px_top)
        px_right = min(composite_w, px_right)
        px_bottom = min(composite_h, px_bottom)

        cropped = composite.crop((px_left, px_top, px_right, px_bottom))
    else:
        cropped = composite

    print(f"  위성영상 크기: {cropped.size[0]}x{cropped.size[1]} px")
    return cropped


def image_to_surfacecolor(image, grid_shape, n_colors=256):
    """
    PIL 이미지를 plotly Surface의 surfacecolor/colorscale로 변환.

    PIL의 색상 양자화를 사용하여 이미지를 이산 색상 세트로 매핑한다.
    """
    from PIL import Image

    rows, cols = grid_shape
    resized = image.resize((cols, rows), Image.LANCZOS)

    # PIL 색상 양자화
    quantized = resized.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    indices = np.array(quantized, dtype=np.float64)

    max_idx = indices.max()
    if max_idx > 0:
        surfacecolor = indices / max_idx
    else:
        surfacecolor = indices

    # plotly colorscale 생성
    actual_colors = int(max_idx) + 1
    colorscale = []
    for i in range(actual_colors):
        sv = i / max_idx if max_idx > 0 else 0
        r = palette[i * 3]
        g = palette[i * 3 + 1]
        b = palette[i * 3 + 2]
        colorscale.append([sv, f"rgb({r},{g},{b})"])

    return surfacecolor, colorscale


def create_3d_figure(elevation, lat_grid, lon_grid,
                     surfacecolor=None, colorscale=None,
                     title="3D 지형도", z_exaggeration=1.5):
    """plotly 인터랙티브 3D 지형도를 생성."""

    if surfacecolor is not None and colorscale is not None:
        surface = go.Surface(
            x=lon_grid,
            y=lat_grid,
            z=elevation,
            surfacecolor=surfacecolor,
            colorscale=colorscale,
            showscale=False,
            connectgaps=True,
            hovertemplate=(
                "경도: %{x:.4f}<br>"
                "위도: %{y:.4f}<br>"
                "고도: %{z:.1f}m"
                "<extra></extra>"
            ),
        )
    else:
        surface = go.Surface(
            x=lon_grid,
            y=lat_grid,
            z=elevation,
            colorscale="Earth",
            colorbar=dict(
                title=dict(text="고도 (m)", side="right"),
                thickness=20,
                len=0.75,
            ),
            connectgaps=True,
            hovertemplate=(
                "경도: %{x:.4f}<br>"
                "위도: %{y:.4f}<br>"
                "고도: %{z:.1f}m"
                "<extra></extra>"
            ),
        )

    fig = go.Figure(data=[surface])

    # aspect ratio 계산 (지형 왜곡 방지)
    lat_range = lat_grid.max() - lat_grid.min()
    lon_range = lon_grid.max() - lon_grid.min()
    elev_range = float(np.nanmax(elevation) - np.nanmin(elevation))

    # 한국 위도 ~37.5N 기준: 1도 위도 ~ 111km, 1도 경도 ~ 88km
    lat_km = lat_range * 111.0
    lon_km = lon_range * 88.0
    z_km = (elev_range / 1000.0) * z_exaggeration

    max_horizontal = max(lat_km, lon_km)
    if max_horizontal == 0:
        max_horizontal = 1.0

    fig.update_layout(
        title=dict(text=title, x=0.5),
        scene=dict(
            xaxis=dict(title="경도 (deg)"),
            yaxis=dict(title="위도 (deg)"),
            zaxis=dict(title="고도 (m)"),
            aspectmode="manual",
            aspectratio=dict(
                x=lon_km / max_horizontal,
                y=lat_km / max_horizontal,
                z=max(z_km / max_horizontal, 0.05),
            ),
            camera=dict(
                eye=dict(x=1.5, y=-1.5, z=1.0),
            ),
        ),
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def main():
    args = parse_args()

    # 좌표 입력
    lat = args.lat
    lon = args.lon
    if lat is None or lon is None:
        print("좌표를 입력하세요 (WGS84):")
        try:
            lat = float(input("  위도  (예: 37.5665): "))
            lon = float(input("  경도  (예: 126.9780): "))
        except (ValueError, EOFError):
            print("유효한 숫자를 입력해주세요.")
            sys.exit(1)

    radius_m = args.radius * 1000
    dem_path = args.dem

    # 검증
    if not Path(dem_path).exists():
        print(f"오류: DEM 파일을 찾을 수 없습니다: {dem_path}")
        sys.exit(1)

    # Step 1: DEM 데이터 추출
    print(f"고도 데이터 추출 중... ({lat:.4f}, {lon:.4f}), 반경={args.radius}km")
    try:
        elevation, lat_grid, lon_grid, bounds = extract_dem_window(
            dem_path, lat, lon, radius_m, max_grid=args.max_grid
        )
    except ValueError as e:
        print(f"오류: {e}")
        sys.exit(1)

    print(f"  격자 크기: {elevation.shape[0]} x {elevation.shape[1]}")
    valid_elev = elevation[~np.isnan(elevation)]
    if len(valid_elev) > 0:
        print(f"  고도 범위: {valid_elev.min():.1f}m ~ {valid_elev.max():.1f}m")
    print(f"  범위 (WGS84): 위도 [{bounds[0]:.4f}, {bounds[2]:.4f}], "
          f"경도 [{bounds[1]:.4f}, {bounds[3]:.4f}]")

    # Step 2: 위성영상 (선택적)
    surfacecolor = None
    colorscale = None

    if args.satellite:
        if not args.api_key:
            print("오류: --satellite 사용시 --api-key가 필요합니다")
            sys.exit(1)

        print("위성영상 가져오는 중...")
        try:
            sat_image = fetch_satellite_tiles(args.api_key, bounds, args.zoom)
            surfacecolor, colorscale = image_to_surfacecolor(
                sat_image, elevation.shape
            )
        except Exception as e:
            print(f"위성영상 가져오기 실패: {e}")
            print("고도 색상 모드로 대체합니다.")

    # Step 3: 3D 시각화 생성
    if surfacecolor is not None:
        title = f"3D 지형도 + 위성영상 ({lat:.4f}, {lon:.4f}), 반경 {args.radius}km"
    else:
        title = f"3D 지형 고도도 ({lat:.4f}, {lon:.4f}), 반경 {args.radius}km"

    print("3D 시각화 생성 중...")
    fig = create_3d_figure(
        elevation, lat_grid, lon_grid,
        surfacecolor=surfacecolor,
        colorscale=colorscale,
        title=title,
        z_exaggeration=args.z_exag,
    )

    if args.output:
        fig.write_html(args.output)
        print(f"HTML 파일 저장: {args.output}")
    else:
        print("브라우저에서 열기...")
        fig.show()


if __name__ == "__main__":
    main()

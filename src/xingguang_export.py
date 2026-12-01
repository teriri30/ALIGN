"""StarLight terminal route exchange, JSON V1.0."""

import json
import math
import os
import re
from pathlib import Path

from pyproj import Geod


XINGGUANG_FORMAT = "XINGGUANG_JSON_V1"
XINGGUANG_WAYPOINT_MODE = "xingguang_waypoints"
XINGGUANG_MAX_POINTS = 1000
XINGGUANG_MAX_FILE_BYTES = 1_000_000
ROUTE_FORMAT_SAMPLE = (
    (117.0823781072, 36.8335370302),
    (117.0824339250, 36.8332167839),
    (117.0822363128, 36.8332126655),
    (117.0822125028, 36.8336330287),
)
_MIN_SPACING_M = 1.0
_GEOD = Geod(ellps="WGS84")


def _validate_coordinates(points):
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("星光 JSON 路线至少需要两个有效点")
    if len(points) > XINGGUANG_MAX_POINTS:
        raise ValueError(
            f"当前星光路线有 {len(points)} 个航点，单个文件最多 {XINGGUANG_MAX_POINTS} 个。"
            "请按地块拆分路线，分别导出。"
        )
    previous = None
    seen = {}
    for index, point in enumerate(points, start=1):
        if (
            not isinstance(point, (list, tuple)) or len(point) != 2
            or any(type(value) not in (float, int) for value in point)
        ):
            raise ValueError(f"星光 JSON 第 {index} 点必须是 [经度, 纬度] 数值对")
        longitude, latitude = point
        if not (73 <= longitude <= 136 and 3 <= latitude <= 54):
            raise ValueError(f"星光 JSON 第 {index} 点超出协议规定的中国境内经纬度范围")
        coordinate = (longitude, latitude)
        if coordinate in seen:
            raise ValueError(f"星光 JSON 第 {index} 点与第 {seen[coordinate]} 点坐标重复，请调整路线")
        if previous is not None:
            _, _, distance = _GEOD.inv(*previous, longitude, latitude)
            if not math.isfinite(distance) or distance <= _MIN_SPACING_M:
                raise ValueError(f"星光 JSON 第 {index - 1} → {index} 点间距必须大于 1 米，请调整路线")
        previous = point
        seen[coordinate] = index


def _validate_file_size(byte_count):
    if byte_count > XINGGUANG_MAX_FILE_BYTES:
        raise ValueError("星光 JSON 单个文件不得超过 1 MB，请按地块拆分后分别导出。")


def format_xingguang_route(points):
    _validate_coordinates(points)
    rows = [f"    [{lon:.10f}, {lat:.10f}]" for lon, lat in points]
    text = '{\n  "points": [\n' + ",\n".join(rows) + "\n  ]\n}\n"
    _validate_file_size(len(text.encode("utf-8")))
    return text


def _decode_route(text):
    def decimal_token(token):
        if not re.fullmatch(r"-?[0-9]+\.[0-9]{7,}", token):
            raise ValueError("星光 JSON 坐标须用普通十进制并至少保留 7 位小数")
        precisions.add(len(token.partition(".")[2]))
        return float(token)

    def root_fields(pairs):
        if len(pairs) != 1 or pairs[0][0] != "points":
            raise ValueError("星光 JSON 根对象只允许一个 points 字段")
        return dict(pairs)

    precisions = set()
    try:
        payload = json.loads(
            text, parse_float=decimal_token, parse_int=decimal_token,
            parse_constant=decimal_token, object_pairs_hook=root_fields,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"星光 JSON 格式无效（第 {exc.lineno} 行，第 {exc.colno} 列）") from exc
    if not isinstance(payload, dict) or len(precisions) != 1:
        raise ValueError("星光 JSON 必须是单一对象，经纬度小数位数须一致")
    points = payload["points"]
    _validate_coordinates(points)
    return [tuple(point) for point in points]


def read_xingguang_route(path):
    validate_xingguang_filename(path)
    with Path(path).open("rb") as handle:
        data = handle.read(XINGGUANG_MAX_FILE_BYTES + 1)
    _validate_file_size(len(data))
    if data.startswith(b"\xef\xbb\xbf"):
        raise ValueError("星光 JSON 文件须使用 UTF-8 无 BOM 编码")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("星光 JSON 文件须使用 UTF-8 无 BOM 编码") from exc
    return _decode_route(text)


def validate_xingguang_filename(path):
    filename = Path(path).name
    if Path(filename).suffix != ".json" or not re.fullmatch(
        r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9_-]+", Path(filename).stem
    ):
        raise ValueError("星光文件名仅允许汉字、英文字母、数字、下划线和连字符，扩展名须为 .json")


def suggest_xingguang_route_path(directory, *, date):
    """Derive a new route filename without renaming or creating the directory."""
    directory = Path(directory)
    label = re.sub(r"[^\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9_-]+", "_", directory.name)
    label = label[:64].strip("_-")
    base = f"作业路线_{label}_{date}" if label else f"作业路线_{date}"
    path = directory / f"{base}.json"
    index = 2
    while os.path.lexists(path):
        path = directory / f"{base}_{index:02d}.json"
        index += 1
    return path


def write_xingguang_route(path, points):
    path = Path(path)
    validate_xingguang_filename(path)
    text = format_xingguang_route(points)
    expected = _decode_route(text)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            if read_xingguang_route(path) != expected:
                raise ValueError("星光 JSON 回读坐标或顺序与待导出路线不符")
        except Exception:
            handle.close()
            path.unlink(missing_ok=True)
            raise
    return expected


def _same_position(first, second):
    return math.hypot(
        first["pixel_x"] - second["pixel_x"], first["pixel_y"] - second["pixel_y"]
    ) <= 1e-6


def _sample_on_straight_edge(first, middle, last):
    delta_x = last[0] - first[0]
    delta_y = last[1] - first[1]
    offset_x = middle[0] - first[0]
    offset_y = middle[1] - first[1]
    squared_length = delta_x * delta_x + delta_y * delta_y
    if not squared_length:
        return math.hypot(offset_x, offset_y) <= 1e-6
    dot = delta_x * offset_x + delta_y * offset_y
    cross = delta_x * offset_y - delta_y * offset_x
    return 0.0 <= dot <= squared_length and abs(cross) <= 1e-6 * math.sqrt(squared_length)


def straight_waypoint_indices(positions):
    indices = []
    for index, position in enumerate(positions):
        while len(indices) >= 2 and _sample_on_straight_edge(
            positions[indices[-2]], positions[indices[-1]], position,
        ):
            indices.pop()
        indices.append(index)
    return indices


def _thin_terminal_vertices(vertices, minimum_distance_m=1.05):
    """Keep endpoints while meeting Xingguang's strict point spacing."""
    if len(vertices) < 2:
        return list(vertices)
    kept = [vertices[0]]
    for vertex in vertices[1:-1]:
        _, _, distance = _GEOD.inv(
            kept[-1]["lon"], kept[-1]["lat"], vertex["lon"], vertex["lat"]
        )
        if math.isfinite(distance) and distance >= minimum_distance_m:
            kept.append(vertex)
    last = vertices[-1]
    while len(kept) > 1:
        _, _, distance = _GEOD.inv(
            kept[-1]["lon"], kept[-1]["lat"], last["lon"], last["lat"]
        )
        if math.isfinite(distance) and distance >= minimum_distance_m:
            break
        kept.pop()
    kept.append(last)
    return kept


def _remove_redundant_approach_joints(points, edge_kinds):
    """DECISION-075/076: omit a redundant joint on a sub-meter approach."""
    def lonlat(point):
        return point["lon"], point["lat"]

    def on_chord(left, joint, right):
        bearing, _, length = _GEOD.inv(*lonlat(left), *lonlat(right))
        toward_joint, _, offset = _GEOD.inv(*lonlat(left), *lonlat(joint))
        angle = math.radians(toward_joint - bearing)
        along = offset * math.cos(angle)
        return (
            length > _MIN_SPACING_M and 0 < along < length
            and abs(offset * math.sin(angle)) <= 0.005
        )

    # Scan back to front to keep preceding indices stable. Do not remove a
    # second joint from the same replacement chord.
    for index in reversed(range(len(edge_kinds))):
        if edge_kinds[index] != "turn_approach":
            continue
        _, _, distance = _GEOD.inv(*lonlat(points[index]), *lonlat(points[index + 1]))
        if not 0 < distance <= _MIN_SPACING_M:
            continue
        for joint in (index, index + 1):
            if not 0 < joint < len(points) - 1:
                continue
            if edge_kinds[joint - 1] is None or edge_kinds[joint] is None:
                continue
            if on_chord(*points[joint - 1:joint + 2]):
                del points[joint]
                edge_kinds[joint - 1:joint + 1] = [None]
                break


def prepare_xingguang_route(
    segments,
    segment_types,
    *,
    preserve_vertices=False,
    waypoint_mode=False,
    allow_curved_turns=False,
):
    """DECISION-075: preserve meaningful joints and all manual vertices."""
    points = []
    edge_kinds = []
    for index, (segment, kind) in enumerate(zip(segments, segment_types, strict=True), start=1):
        if len(segment) < 2:
            raise ValueError(f"星光 JSON 第 {index} 段少于两个点")
        if kind not in {"work", "entry", "exit", "turn", "turn_approach"}:
            raise ValueError(f"星光 JSON 第 {index} 段含终端无法表达的动作（{kind}）")
        if points and not _same_position(points[-1], segment[0]):
            raise ValueError(f"星光 JSON 第 {index} 段与上一段不连续，请在路线编辑器中连接")
        vertices = segment
        if not waypoint_mode:
            positions = [(point["pixel_x"], point["pixel_y"]) for point in segment]
            indices = straight_waypoint_indices(positions)
            if kind != "work" and len(indices) > 2 and not allow_curved_turns:
                raise ValueError(f"星光 JSON 第 {index} 段含转向曲线，请调整为直线段与折点转向")
            if not preserve_vertices and not (allow_curved_turns and kind != "work"):
                vertices = [segment[item] for item in indices]
        if allow_curved_turns and not preserve_vertices:
            vertices = _thin_terminal_vertices(vertices)
        edge_kinds.extend([kind] * (len(vertices) - 1))
        points.extend(vertices[1:] if points else vertices)
    if allow_curved_turns and not preserve_vertices and not waypoint_mode:
        _remove_redundant_approach_joints(points, edge_kinds)
    _decode_route(format_xingguang_route([(point["lon"], point["lat"]) for point in points]))
    return points

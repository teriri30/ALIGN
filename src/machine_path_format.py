"""On-disk layout of ALIGN's numbered terminal PATH compatibility variant."""

import math
import re


MACHINE_COMPATIBILITY_MAX_POINTS_PER_FILE = 50
MACHINE_COMPATIBILITY_INFM_LINE = "$INFM,0,0.7,0.7,0.7,0.7,0,5,0*"
# 华南农大终端真实样例（第三/五/六行.txt，2026-08 由用户提供）坐标为 10 位小数；
# 早期核验样例为 8 位。回读两种都接受，写出统一用 10 位与终端样例一致。
_COORDINATE = re.compile(r"-?[0-9]+\.[0-9]{8,10}")
_OFFSET = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


def read_machine_path_count(path):
    """DECISION-001: read and validate every record, including physical line endings."""
    text = path.read_bytes().decode("ascii")
    if "\r" in text or not text.endswith("\n"):
        raise ValueError("兼容 TXT 必须使用 LF 换行，每条记录以 LF 结束")
    *rows, final_record, _ = text.split("\n")
    if final_record != MACHINE_COMPATIBILITY_INFM_LINE:
        raise ValueError("缺少固定的 $INFM 结束记录，或结束记录内容不符")
    total = len(rows)
    if not 1 <= total <= MACHINE_COMPATIBILITY_MAX_POINTS_PER_FILE:
        raise ValueError(f"兼容 TXT 单卷航点数须为 1–{MACHINE_COMPATIBILITY_MAX_POINTS_PER_FILE}，当前为 {total}")
    for index, row in enumerate(rows):
        fields = row[:-1].split(",") if row.endswith("*") else []
        if len(fields) != 9 or fields[:2] != ["$PATH", "0"]:
            raise ValueError(f"第 {index + 1} 行须为 $PATH 记录，路线编号为 0，并以 * 结束")
        if fields[2] != str(index) or fields[3] != str(total):
            raise ValueError(f"第 {index + 1} 行索引或本卷点数不符，应为 {index},{total}")
        latitude, longitude, offset_x, offset_y, status = fields[4:]
        if (
            not _COORDINATE.fullmatch(latitude) or not _COORDINATE.fullmatch(longitude)
            or not -90 <= float(latitude) <= 90 or not -180 <= float(longitude) <= 180
        ):
            raise ValueError(f"第 {index + 1} 行须为有效的 WGS84 纬度、经度，各保留 8–10 位小数")
        if not all(_OFFSET.fullmatch(value) and math.isfinite(float(value)) for value in (offset_x, offset_y)):
            raise ValueError(f"第 {index + 1} 行偏移量须为有限的普通十进制数值")
        if status != "2":
            raise ValueError(f"第 {index + 1} 行的终端状态码必须为 2")
    return total

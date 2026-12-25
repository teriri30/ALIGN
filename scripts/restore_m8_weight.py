"""按登记哈希拼接分片权重（DECISION-093）。

Mask2Former M8 第61轮权重 190 MB，超过 GitHub 普通单文件 100 MB 上限，不能直接入库。
权重以 <100 MB 的分片存放在 data/model_parts/Mask2Former_M8_e061.pt.part-*，
构建前由本脚本按文件名顺序拼接回 data/models/Mask2Former_M8_e061.pt，
并核对 model_registry.json 登记的 SHA-256。本地已有权重且哈希一致时不重写。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Mask2Former_M8_e061.pt"
PARTS_DIR = ROOT / "data" / "model_parts"
DEST = ROOT / "data" / "models" / NAME
REGISTRY = ROOT / "data" / "models" / "model_registry.json"


def registered_sha256(registry_path: Path = REGISTRY) -> str:
    payload = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    for item in payload.get("models", []):
        if item.get("name") == NAME and item.get("sha256"):
            return str(item["sha256"])
    raise ValueError(f"model_registry.json 未登记 {NAME} 的 SHA-256")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def restore(parts_dir: Path = PARTS_DIR, dest: Path = DEST, expected_sha: str | None = None) -> str:
    """Returns 'present' when dest already matches, 'restored' after joining parts."""
    expected_sha = expected_sha or registered_sha256()
    dest = Path(dest)
    if dest.is_file() and _sha256_file(dest) == expected_sha:
        return "present"
    parts = sorted(Path(parts_dir).glob(NAME + ".part-*"))
    if not parts:
        raise FileNotFoundError(f"{parts_dir} 下没有 {NAME}.part-* 分片")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_name(dest.name + ".joining")
    digest = hashlib.sha256()
    with open(staging, "wb") as out:
        for part in parts:
            with open(part, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    out.write(chunk)
                    digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha:
        staging.unlink(missing_ok=True)
        raise ValueError(f"拼接后的 SHA-256 不匹配：{actual} != {expected_sha}")
    staging.replace(dest)
    return "restored"


def main() -> int:
    try:
        status = restore()
    except (OSError, ValueError) as exc:
        print(f"restore_m8_weight: {exc}", file=sys.stderr)
        return 1
    print(f"restore_m8_weight: {status} ({NAME})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

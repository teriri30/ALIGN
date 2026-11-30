"""Verify an exported route manifest without starting the GUI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from machine_path_format import MACHINE_COMPATIBILITY_INFM_LINE, read_machine_path_count
from provenance import file_sha256, verify_record_integrity
from xingguang_export import XINGGUANG_FORMAT, read_xingguang_route


def _resolve_recorded_path(recorded: str, manifest_path: Path) -> Path:
    path = Path(recorded)
    if path.is_file():
        return path
    sibling = manifest_path.parent / path.name
    return sibling


def verify_manifest(manifest_file: os.PathLike | str, verify_sources: bool = False) -> list[str]:
    """DECISION-001: independently verify a formal route and evidence chain."""
    manifest_path = Path(manifest_file).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []

    output = payload.get("output", {})
    output_path = _resolve_recorded_path(str(output.get("path", "")), manifest_path)
    if not output_path.is_file():
        errors.append(f"output file is missing: {output_path}")
    elif file_sha256(output_path) != str(output.get("sha256", "")):
        errors.append("output SHA-256 does not match manifest")

    path_protocol = output.get("path_protocol") or {}
    is_xingguang = output.get("format") == XINGGUANG_FORMAT
    if is_xingguang and output_path.is_file():
        try:
            points = read_xingguang_route(output_path)
            if type(output.get("point_count")) is not int or len(points) != output["point_count"]:
                errors.append(f"星光 JSON 回读点数与清单不符: {output_path}")
        except (OSError, ValueError) as exc:
            errors.append(f"星光 JSON 回读失败: {output_path} ({exc})")
    if str(output.get("format", "")).upper() == "$PATH_MACHINE_COMPAT":
        final_record = path_protocol.get("final_record")
        if final_record and final_record != MACHINE_COMPATIBILITY_INFM_LINE:
            errors.append("manifest final record does not match machine compatibility format")
        status_codes = path_protocol.get("status_codes") or {}
        if str(status_codes.get("file_record_status", "2")) != "2":
            errors.append("manifest status code does not match machine compatibility format")
        output_files = list(path_protocol.get("output_files") or [])
        if not output_files:
            output_files = [str(output.get("path", ""))]
        points_per_file = list(path_protocol.get("points_per_file") or [])
        integrity_entries = list(path_protocol.get("output_file_integrity") or [])
        expected_total = output.get("point_count")
        actual_total = 0
        for index, recorded in enumerate(output_files):
            entry = integrity_entries[index] if index < len(integrity_entries) else {}
            if not isinstance(entry, dict):
                entry = {}
            recorded_path = str(entry.get("path") or recorded)
            path = _resolve_recorded_path(recorded_path, manifest_path)
            expected_hash = str(entry.get("sha256") or "")
            if not path.is_file():
                errors.append(f"output file is missing: {path}")
                continue
            if expected_hash and file_sha256(path) != expected_hash:
                if index == 0:
                    message = "output SHA-256 does not match manifest"
                else:
                    message = f"output file SHA-256 does not match manifest: {path}"
                if message not in errors:
                    errors.append(message)
            expected_count = entry.get("point_count")
            if expected_count is None and index < len(points_per_file):
                expected_count = points_per_file[index]
            if expected_count is not None:
                try:
                    expected_count = int(expected_count)
                except (TypeError, ValueError):
                    errors.append(f"manifest point count is invalid: {path}")
                    expected_count = None
            try:
                count = read_machine_path_count(path)
            except (OSError, ValueError) as exc:
                errors.append(f"兼容 TXT 回读失败: {path} ({exc})")
                continue
            actual_total += count
            if expected_count is not None and count != expected_count:
                errors.append(
                    "machine output point count does not match manifest: "
                    f"{path} (expected {expected_count}, got {count})"
                )
        if expected_total is not None:
            try:
                if actual_total != int(expected_total):
                    errors.append(
                        "machine output total point count does not match manifest: "
                        f"(expected {int(expected_total)}, got {actual_total})"
                    )
            except (TypeError, ValueError):
                errors.append("manifest total point count is invalid")

    analysis = payload.get("analysis", {})
    stages = analysis.get("stage_provenance", {})
    validation = analysis.get("validation") or {}
    manual = path_protocol.get("manual_route")
    manual_preview = (
        is_xingguang
        and isinstance(manual, dict)
        and manual.get("schema") == "align.manual-route.v1"
        and manual.get("automatic_planning_provenance_valid") is False
        and path_protocol.get("manual_route_validated") is True
        and output.get("preview_only") is True
        and output.get("machine_executable") is False
    )
    geometry_only = (
        manual_preview
        and validation.get("route_geometry_source") == "manual_control_edit_validated"
        and validation.get("valid") is True
        and validation.get("crop_evidence_available") is False
    )
    for stage in ("inference", "mask", "path"):
        record = stages.get(stage) or {}
        if not record:
            if geometry_only or (stage == "path" and manual_preview):
                continue
            errors.append(f"{stage} provenance record is missing")
            continue
        try:
            verify_record_integrity(record)
        except ValueError as exc:
            errors.append(f"{stage} provenance is invalid: {exc}")

    if verify_sources:
        sources = [("source image", payload.get("source_image", {}))]
        if not geometry_only or stages.get("inference"):
            sources.append(("model", payload.get("model", {})))
        for label, item in sources:
            recorded_path = str(item.get("path", ""))
            expected = str(item.get("sha256", ""))
            path = _resolve_recorded_path(recorded_path, manifest_path)
            if not path.is_file():
                errors.append(f"{label} file is missing: {path}")
            elif not expected or file_sha256(path) != expected:
                errors.append(f"{label} SHA-256 does not match manifest")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Path to <route>.manifest.json")
    parser.add_argument(
        "--verify-sources",
        action="store_true",
        help="also hash the recorded source GeoTIFF and model",
    )
    args = parser.parse_args(argv)
    errors = verify_manifest(args.manifest, verify_sources=args.verify_sources)
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("PASS: manifest and recorded artifacts are internally consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

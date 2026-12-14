"""Offline unit tests for Creative Inspector cache, carousels, text-only bypass, and 88-asset coverage."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
from tools import creative_inspector  # noqa: E402


def _forbid_vlm_calls(*args, **kwargs):  # type: ignore[no-untyped-def]
    raise AssertionError("Unexpected live VLM call when offline cache/bypass was expected.")


def test_cache_hit_makes_zero_api_calls(monkeypatch) -> None:
    monkeypatch.setattr(creative_inspector, "_make_gemini_client", _forbid_vlm_calls)
    monkeypatch.setattr(creative_inspector, "_get_thread_client", _forbid_vlm_calls)

    # Use an already-populated entry in a temp cache copy for ad_71
    norm_path = "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
    file_hash = creative_inspector._sha256_file(config.DATASET_DIR / norm_path)

    with tempfile.TemporaryDirectory() as td:
        tmp_cache = Path(td) / "cache.json"
        tmp_cache.write_text(
            json.dumps(
                {
                    "schema_version": creative_inspector.CACHE_SCHEMA_VERSION,
                    "assets": {
                        norm_path: {
                            "schema_version": creative_inspector.CACHE_SCHEMA_VERSION,
                            "media_path": norm_path,
                            "media_type": "image",
                            "file_sha256": file_hash,
                            "extracted": {
                                "verbatim_ocr_text": ["Amul"],
                                "detected_languages": ["en"],
                                "spatial_zones": {
                                    "top": ["Amul"],
                                    "middle": [],
                                    "bottom": [],
                                    "left_right_edges": [],
                                    "center_overlay": [],
                                },
                                "safe_zone_and_crop_risk": "none",
                                "key_visual_subjects": ["parlour"],
                                "brand_and_color_cues": ["red"],
                                "summary": "Amul poster",
                            },
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        res = creative_inspector.inspect_ad_creative(
            "ad_71", focus_question=None, cache_path=tmp_cache
        )
        assert res["media_type"] == "image"
        assert len(res["slides"]) == 1
        assert res["slides"][0]["cache_hit"] is True
        assert res["slides"][0]["extracted"]["verbatim_ocr_text"] == ["Amul"]


def test_newline_carousel_splits_into_ordered_slides(monkeypatch) -> None:
    monkeypatch.setattr(creative_inspector, "_make_gemini_client", _forbid_vlm_calls)
    monkeypatch.setattr(creative_inspector, "_get_thread_client", _forbid_vlm_calls)

    res = creative_inspector.inspect_ad_creative(
        "ad_103", focus_question=None, cache_path=config.MEDIA_CACHE_PATH
    )
    assert res["media_type"] == "carousel"
    assert len(res["slides"]) == 3
    assert [s["slide_index"] for s in res["slides"]] == [1, 2, 3]
    assert res["slides"][0]["media_path"].endswith("-01.jpg")
    assert res["slides"][1]["media_path"].endswith("-02.jpg")
    assert res["slides"][2]["media_path"].endswith("-03.jpg")
    assert all(s["cache_hit"] is True for s in res["slides"])


def test_text_only_ad_makes_zero_api_calls(monkeypatch) -> None:
    monkeypatch.setattr(creative_inspector, "_make_gemini_client", _forbid_vlm_calls)
    monkeypatch.setattr(creative_inspector, "_get_thread_client", _forbid_vlm_calls)

    res = creative_inspector.inspect_ad_creative(
        "ad_12", focus_question=None, cache_path=config.MEDIA_CACHE_PATH
    )
    assert res["media_type"] == "text_only"
    assert res["slides"] == []
    assert res["media_paths"] == []
    assert isinstance(res["ad_copy"], str) and len(res["ad_copy"]) > 0


def test_all_88_unique_media_assets_present_and_non_empty_in_cache() -> None:
    unique_paths = creative_inspector.list_all_unique_media_paths()
    assert len(unique_paths) == 88
    assert config.MEDIA_CACHE_PATH.exists()

    cache = json.loads(config.MEDIA_CACHE_PATH.read_text(encoding="utf-8"))
    assets = cache.get("assets", {})
    assert len(assets) >= 88

    for norm_path in unique_paths:
        assert norm_path in assets, f"Missing from media_cache.json: {norm_path}"
        entry = assets[norm_path]
        assert entry["schema_version"] == creative_inspector.CACHE_SCHEMA_VERSION
        ext = entry.get("extracted")
        assert isinstance(ext, dict), f"Missing extracted dict for {norm_path}"
        assert isinstance(ext.get("summary"), str) and ext["summary"].strip() != ""
        if norm_path.endswith(".mp4"):
            assert len(ext.get("timeline", [])) > 0, f"Empty timeline for {norm_path}"
        else:
            assert (
                len(ext.get("verbatim_ocr_text", [])) > 0
                or len(ext.get("key_visual_subjects", [])) > 0
            ), f"Empty visual/OCR extraction for {norm_path}"

"""Disk-cached spatial VLM media inspector and targeted live re-query tool."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
import telemetry  # noqa: E402
from tools import sql_evidence  # noqa: E402

CACHE_SCHEMA_VERSION = "v1"
INLINE_SIZE_LIMIT_BYTES = 15 * 1024 * 1024  # 15 MB

_CACHE_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()
_PACE_LOCK = threading.Lock()
_NEXT_ALLOWED_TS = 0.0
_MIN_REQUEST_INTERVAL_SECONDS = 5.0  # ~12 RPM ceiling across workers (safe under 15 RPM)
_CROP_PCT_PATTERN = None


class SpatialZoneMap(BaseModel):
    """Text and visual elements mapped by image region."""

    top: list[str] = Field(default_factory=list)
    middle: list[str] = Field(default_factory=list)
    bottom: list[str] = Field(default_factory=list)
    left_right_edges: list[str] = Field(default_factory=list)
    center_overlay: list[str] = Field(default_factory=list)


class ImageMediaExtraction(BaseModel):
    """Structured VLM extraction schema for still creative images (.jpg)."""

    verbatim_ocr_text: list[str] = Field(default_factory=list)
    detected_languages: list[str] = Field(default_factory=list)
    spatial_zones: SpatialZoneMap
    safe_zone_and_crop_risk: str
    key_visual_subjects: list[str] = Field(default_factory=list)
    brand_and_color_cues: list[str] = Field(default_factory=list)
    summary: str


class VideoSceneSegment(BaseModel):
    """One timestamped segment of a video aligned from 00:00."""

    start_timestamp: str
    end_timestamp: str
    visual_description: str
    on_screen_text: list[str] = Field(default_factory=list)
    spoken_audio_or_sfx: str


class VideoMediaExtraction(BaseModel):
    """Structured VLM extraction schema for video creatives (.mp4)."""

    estimated_duration_seconds: float
    detected_languages: list[str] = Field(default_factory=list)
    timeline: list[VideoSceneSegment] = Field(default_factory=list)
    opening_hook_summary: str
    product_demo_timestamps: list[str] = Field(default_factory=list)
    cta_timing: str
    safe_zone_and_crop_risk: str
    summary: str


_IMAGE_INDEX_PROMPT = """Analyze this full, uncropped advertising image carefully.
Return structured JSON capturing:
1. verbatim_ocr_text: EVERY piece of visible text verbatim (headlines, subheads, addresses, store/city names, prices, promo codes, dates, disclaimers, badges, UI labels, CTA buttons). Preserve exact spelling and non-English scripts.
2. detected_languages: All languages visible in the image.
3. spatial_zones: Exact text and visual elements appearing in top, middle, bottom, left_right_edges, and center_overlay. Be precise about whether any address, badge, or disclaimer sits near the bottom or edges.
4. safe_zone_and_crop_risk: Explain what elements/text would be preserved or cut off under vertical, square, or top-percentage crops.
5. key_visual_subjects: Concrete objects, people, products, app screens, cup counts, and backgrounds shown.
6. brand_and_color_cues: Brand logos, colors, and packaging cues.
7. summary: Concise 1-2 sentence description."""

_VIDEO_INDEX_PROMPT = """Analyze this full advertising video carefully from start to finish.
CRITICAL: Measure ALL timestamps strictly from 00:00 at the very beginning of this video file (MM:SS format, e.g. 00:00 to 00:03).
Return structured JSON capturing:
1. estimated_duration_seconds: Approximate total video duration in seconds.
2. detected_languages: All spoken and on-screen languages.
3. timeline: Chronological scene-by-scene segments from 00:00 to the end, noting exact start_timestamp, end_timestamp, visual_description, verbatim on_screen_text/captions/UI buttons, and spoken_audio_or_sfx (explicitly note if silent or music-only without speech).
4. opening_hook_summary: What happens in the opening 00:00-00:03 and whether the key message works without sound.
5. product_demo_timestamps: Exact MM:SS-MM:SS ranges where a product demo, app selector, or core workflow is shown.
6. cta_timing: Exact timestamp and wording/visual of any call-to-action or end-card.
7. safe_zone_and_crop_risk: Notes on text or UI near edges/top/bottom.
8. summary: Concise 1-2 sentence description."""


def _normalize_rel_path(media_path: str) -> str:
    return media_path.strip().replace("\\", "/")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mime_type_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".mp4":
        return "video/mp4"
    return "application/octet-stream"


def _load_cache_unlocked(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {"schema_version": CACHE_SCHEMA_VERSION, "assets": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("assets"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema_version": CACHE_SCHEMA_VERSION, "assets": {}}


def _save_cache_unlocked(cache_path: Path, data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{threading.get_ident()}")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, cache_path)


def _get_cached_entry(
    norm_path: str,
    file_hash: str,
    cache_path: Path = config.MEDIA_CACHE_PATH,
) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        cache = _load_cache_unlocked(cache_path)
        entry = cache.get("assets", {}).get(norm_path)
        if (
            isinstance(entry, dict)
            and entry.get("schema_version") == CACHE_SCHEMA_VERSION
            and entry.get("file_sha256") == file_hash
            and isinstance(entry.get("extracted"), dict)
        ):
            return entry
    return None


def _upsert_cache_entry(
    norm_path: str,
    entry: dict[str, Any],
    cache_path: Path = config.MEDIA_CACHE_PATH,
) -> None:
    with _CACHE_LOCK:
        cache = _load_cache_unlocked(cache_path)
        cache["schema_version"] = CACHE_SCHEMA_VERSION
        cache.setdefault("assets", {})[norm_path] = entry
        _save_cache_unlocked(cache_path, cache)


def _pace_vlm_request(min_interval_s: float = _MIN_REQUEST_INTERVAL_SECONDS) -> None:
    """Thread-safe slot reservation enforcing ~12 RPM across concurrent VLM workers."""
    global _NEXT_ALLOWED_TS
    with _PACE_LOCK:
        now = time.monotonic()
        wait_s = max(0.0, _NEXT_ALLOWED_TS - now)
        _NEXT_ALLOWED_TS = max(now, _NEXT_ALLOWED_TS) + min_interval_s
    if wait_s > 0:
        time.sleep(wait_s)


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    # Fail fast on daily quota exhaustion (no pointless retries)
    if "generaterequestsperday" in msg or "perday" in msg:
        return False
    if isinstance(exc, (TimeoutError, OSError)):
        return True
    exc_name = type(exc).__name__.lower()
    if any(tok in exc_name for tok in ("timeout", "remoteprotocol", "connecterror", "protocolerror")):
        return True
    for token in (
        "429",
        "500",
        "502",
        "503",
        "504",
        "resource_exhausted",
        "rate",
        "timeout",
        "timed out",
        "temporarily",
        "connection reset",
        "eof occurred",
    ):
        if token in msg:
            return True
    code = getattr(exc, "code", None)
    return code in (429, 500, 502, 503, 504)


def _call_with_backoff(
    fn: Any,
    max_attempts: int = config.API_MAX_ATTEMPTS,
    retry_log: list[str] | None = None,
    label: str = "",
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable_error(exc):
                raise
            if retry_log is not None:
                retry_log.append(f"{label} (attempt {attempt}: {type(exc).__name__}: {str(exc)[:120]})")
            delay = min(30.0, (2 ** (attempt - 1)) + random.uniform(0.1, 0.8))
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _make_gemini_client() -> genai.Client:
    api_key = config.get_gemini_api_key()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY in environment.")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=config.API_TIMEOUT_SECONDS * 1000),
    )


def _get_thread_client() -> genai.Client:
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = _make_gemini_client()
        _THREAD_LOCAL.client = client
    return client


def _prepare_media_parts(
    client: genai.Client,
    abs_paths: list[Path],
    uploaded_handles: list[Any],
) -> list[Any]:
    """Build inline Part objects or upload larger videos via Gemini Files API."""
    parts: list[Any] = []
    for path in abs_paths:
        mime = _mime_type_for_path(path)
        size = path.stat().st_size
        if size <= INLINE_SIZE_LIMIT_BYTES:
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mime))
        else:
            uploaded = _call_with_backoff(
                lambda p=path, m=mime: client.files.upload(file=str(p), config={"mime_type": m})
            )
            uploaded_handles.append(uploaded)
            poll_limit_s = 90.0
            deadline = time.monotonic() + poll_limit_s
            while getattr(getattr(uploaded, "state", None), "name", "ACTIVE") == "PROCESSING":
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Timed out after {poll_limit_s:.0f}s waiting for uploaded file {path.name} to activate."
                    )
                time.sleep(1.5)
                uploaded = client.files.get(name=uploaded.name)
            state_name = getattr(getattr(uploaded, "state", None), "name", "ACTIVE")
            if state_name == "FAILED":
                raise RuntimeError(f"Gemini Files API processing failed for {path.name}.")
            parts.append(uploaded)
    return parts


def _cleanup_uploaded_handles(client: genai.Client, handles: list[Any]) -> None:
    for handle in handles:
        name = getattr(handle, "name", None)
        if name:
            try:
                client.files.delete(name=name)
            except Exception:  # noqa: BLE001
                pass


def _index_single_asset(
    norm_path: str,
    *,
    cache_path: Path = config.MEDIA_CACHE_PATH,
    tracker: telemetry.UsageTracker | None = None,
    phase: telemetry.PhaseType = "production",
    case_id: str = "media_index",
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """Return cached asset extraction or run VLM indexing on miss and persist atomically."""
    abs_path = config.DATASET_DIR / norm_path
    if not abs_path.exists():
        return {"media_path": norm_path, "error": f"Missing media file: {abs_path}"}

    file_hash = _sha256_file(abs_path)
    cached = _get_cached_entry(norm_path, file_hash, cache_path=cache_path)
    if cached is not None:
        return {**cached, "cache_hit": True}

    active_client = client or _get_thread_client()
    is_video = abs_path.suffix.lower() == ".mp4"
    schema_cls = VideoMediaExtraction if is_video else ImageMediaExtraction
    prompt = _VIDEO_INDEX_PROMPT if is_video else _IMAGE_INDEX_PROMPT
    uploaded_handles: list[Any] = []
    retry_log: list[str] = []

    try:
        media_parts = _prepare_media_parts(active_client, [abs_path], uploaded_handles)
        t0 = time.perf_counter()

        def _invoke() -> Any:
            _pace_vlm_request()
            return active_client.models.generate_content(
                model=config.VLM_MODEL,
                contents=[*media_parts, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                ),
            )

        response = _call_with_backoff(
            _invoke,
            retry_log=retry_log,
            label=norm_path,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        _cleanup_uploaded_handles(active_client, uploaded_handles)

    if tracker is not None:
        tracker.record_gemini_response(
            case_id=case_id,
            phase=phase,
            model=config.VLM_MODEL,
            purpose="media_cache",
            response=response,
            latency_ms=latency_ms,
        )

    parsed = schema_cls.model_validate_json(response.text)
    entry = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "media_path": norm_path,
        "media_type": "video" if is_video else "image",
        "file_size_bytes": abs_path.stat().st_size,
        "file_sha256": file_hash,
        "model": config.VLM_MODEL,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "extracted": parsed.model_dump(mode="json"),
    }
    _upsert_cache_entry(norm_path, entry, cache_path=cache_path)
    return {**entry, "cache_hit": False, "retries": retry_log}


def _maybe_build_top_crop_part(abs_path: Path, focus_question: str) -> tuple[types.Part, str] | None:
    """If focus_question explicitly asks about a top-N% image crop, render an in-memory preview."""
    import re

    if abs_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        return None
    match = re.search(r"\btop\s+(\d{1,2})\s*%", focus_question, flags=re.IGNORECASE)
    if not match:
        return None
    pct = int(match.group(1))
    if not (5 <= pct <= 95):
        return None
    with Image.open(abs_path) as img:
        w, h = img.size
        crop_h = max(1, int(round(h * (pct / 100.0))))
        cropped = img.crop((0, 0, w, crop_h))
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=95)
    return (
        types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"),
        f"Temporary top-{pct}% cropped preview ({w}x{crop_h} from {w}x{h}) of {abs_path.name}.",
    )


def _run_live_focus_query(
    *,
    ad_record: dict[str, Any],
    abs_paths: list[Path],
    focus_question: str,
    case_id: str,
    tracker: telemetry.UsageTracker | None,
    phase: telemetry.PhaseType,
) -> str:
    """Run a targeted live VLM call against actual media asset(s) to answer focus_question."""
    client = _make_gemini_client()
    uploaded_handles: list[Any] = []
    try:
        contents: list[Any] = []
        if len(abs_paths) > 1:
            for idx, p in enumerate(abs_paths, start=1):
                contents.append(f"Carousel slide {idx} of {len(abs_paths)} ({p.name}):")
                contents.extend(_prepare_media_parts(client, [p], uploaded_handles))
        else:
            contents.extend(_prepare_media_parts(client, abs_paths, uploaded_handles))
            crop_preview = _maybe_build_top_crop_part(abs_paths[0], focus_question)
            if crop_preview is not None:
                crop_part, crop_label = crop_preview
                contents.append(crop_label)
                contents.append(crop_part)

        prompt = (
            f"Inspect the attached original creative media for ad {ad_record['ad_id']} "
            f"(brand: {ad_record.get('brand')}, CTA: {ad_record.get('cta')}, "
            f"ad_copy: {ad_record.get('ad_copy')!r}).\n"
            f"Answer this specific verification question concisely, citing exact verbatim text, "
            f"spatial placement (top/middle/bottom/edges), or timestamps measured from 00:00:\n"
            f"{focus_question}"
        )
        contents.append(prompt)
        t0 = time.perf_counter()

        def _invoke_focus() -> Any:
            _pace_vlm_request()
            return client.models.generate_content(
                model=config.VLM_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(temperature=0.0),
            )

        response = _call_with_backoff(_invoke_focus)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        _cleanup_uploaded_handles(client, uploaded_handles)

    if tracker is not None:
        tracker.record_gemini_response(
            case_id=case_id,
            phase=phase,
            model=config.VLM_MODEL,
            purpose="creative_focus_check",
            response=response,
            latency_ms=latency_ms,
        )
    return (response.text or "").strip()


def inspect_ad_creative(
    ad_id: str,
    case_id: str | None = None,
    focus_question: str | None = None,
    mode: sql_evidence.RequestMode = "scored",
    tracker: telemetry.UsageTracker | None = None,
    phase: telemetry.PhaseType = "production",
    cache_path: Path = config.MEDIA_CACHE_PATH,
) -> dict[str, Any]:
    """Inspect one ad's copy, CTA, and media slides (cached base facts + optional live focus check)."""
    ads_map = sql_evidence._fetch_ads_map(ad_ids=[ad_id])
    ad_record = ads_map.get(ad_id)
    if ad_record is None:
        return {"ad_id": ad_id, "error": f"Unknown ad_id: {ad_id}"}

    media_paths = [_normalize_rel_path(p) for p in ad_record.get("media_paths", [])]
    if not media_paths:
        return {
            "ad_id": ad_id,
            "campaign_id": ad_record["campaign_id"],
            "ad_source": ad_record["ad_source"],
            "brand": ad_record["brand"],
            "ad_copy": ad_record["ad_copy"],
            "cta": ad_record["cta"],
            "media_type": "text_only",
            "media_paths": [],
            "slides": [],
            "focus_answer": None,
        }

    slides: list[dict[str, Any]] = []
    abs_paths: list[Path] = []
    missing_errors: list[str] = []
    trace_cid = case_id or ad_id

    for idx, norm_path in enumerate(media_paths, start=1):
        abs_p = config.DATASET_DIR / norm_path
        if not abs_p.exists():
            missing_errors.append(f"Missing file: {norm_path}")
            slides.append({"slide_index": idx, "media_path": norm_path, "error": "Missing file"})
            continue
        abs_paths.append(abs_p)
        asset_res = _index_single_asset(
            norm_path,
            cache_path=cache_path,
            tracker=tracker,
            phase=phase,
            case_id=trace_cid,
        )
        slides.append(
            {
                "slide_index": idx,
                "media_path": norm_path,
                "media_type": asset_res.get("media_type"),
                "cache_hit": asset_res.get("cache_hit", False),
                "extracted": asset_res.get("extracted"),
                "error": asset_res.get("error"),
            }
        )

    focus_answer: str | None = None
    if focus_question and abs_paths:
        focus_answer = _run_live_focus_query(
            ad_record=ad_record,
            abs_paths=abs_paths,
            focus_question=focus_question,
            case_id=trace_cid,
            tracker=tracker,
            phase=phase,
        )

    media_type = (
        "carousel"
        if len(media_paths) > 1
        else (slides[0].get("media_type") if slides else "unknown")
    )
    out = {
        "ad_id": ad_id,
        "campaign_id": ad_record["campaign_id"],
        "ad_source": ad_record["ad_source"],
        "brand": ad_record["brand"],
        "ad_copy": ad_record["ad_copy"],
        "cta": ad_record["cta"],
        "media_type": media_type,
        "media_paths": media_paths,
        "slides": slides,
        "focus_answer": focus_answer,
    }
    if missing_errors:
        out["errors"] = missing_errors
    return out


def inspect_creative_media(
    ad_ids: list[str],
    case_id: str | None = None,
    focus_question: str | None = None,
    mode: sql_evidence.RequestMode = "scored",
    tracker: telemetry.UsageTracker | None = None,
    phase: telemetry.PhaseType = "production",
    cache_path: Path = config.MEDIA_CACHE_PATH,
) -> dict[str, Any]:
    """Tool 4: Inspect one or more ad_ids with optional live focus_question."""
    results = [
        inspect_ad_creative(
            ad_id=aid,
            case_id=case_id,
            focus_question=focus_question,
            mode=mode,
            tracker=tracker,
            phase=phase,
            cache_path=cache_path,
        )
        for aid in ad_ids
    ]
    return {"case_id": case_id, "ads": results}


def list_all_unique_media_paths() -> list[str]:
    """Return sorted unique normalized relative media paths across ads.sqlite and dataset/media/."""
    ads_map = sql_evidence._fetch_ads_map()
    unique = {
        _normalize_rel_path(p)
        for ad in ads_map.values()
        for p in ad.get("media_paths", [])
    }
    disk_files = {
        str(p.relative_to(config.DATASET_DIR)).replace("\\", "/")
        for p in config.MEDIA_DIR.rglob("*")
        if p.is_file()
    }
    return sorted(unique | disk_files)


def index_all_media(
    *,
    cache_path: Path = config.MEDIA_CACHE_PATH,
    events_path: Path = config.MEDIA_INDEX_USAGE_EVENTS_PATH,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Resumable concurrent indexing over all unique media assets."""
    all_paths = list_all_unique_media_paths()
    total = len(all_paths)
    tracker = telemetry.UsageTracker(events_path=events_path, run_id="media_index")
    t_batch_start = time.perf_counter()

    hits = 0
    indexed = 0
    errors: list[dict[str, str]] = []
    retried_assets: list[str] = []

    def _worker(norm_path: str) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        res = _index_single_asset(
            norm_path,
            cache_path=cache_path,
            tracker=tracker,
            phase="production",
            case_id="media_index",
            client=None,
        )
        return res, (time.perf_counter() - t0)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {pool.submit(_worker, p): p for p in all_paths}
        for fut in as_completed(futures):
            norm_p = futures[fut]
            done += 1
            try:
                res, elapsed_s = fut.result()
                if res.get("retries"):
                    retried_assets.extend(res["retries"])
                if res.get("error"):
                    errors.append({"media_path": norm_p, "error": str(res["error"])})
                    print(f"[{done}/{total}] {norm_p} -> ERR ({elapsed_s:.1f}s): {res['error']}", flush=True)
                elif res.get("cache_hit"):
                    hits += 1
                    print(f"[{done}/{total}] {norm_p} -> HIT ({elapsed_s:.1f}s)", flush=True)
                else:
                    indexed += 1
                    retry_tag = f" [retried x{len(res.get('retries', []))}]" if res.get("retries") else ""
                    print(f"[{done}/{total}] {norm_p} -> OK ({elapsed_s:.1f}s){retry_tag}", flush=True)
            except Exception as exc:  # noqa: BLE001
                errors.append({"media_path": norm_p, "error": str(exc)})
                print(f"[{done}/{total}] {norm_p} -> ERR: {exc}", flush=True)

    wall_seconds = round(time.perf_counter() - t_batch_start, 2)
    all_events = telemetry.UsageTracker.load_events(events_path)
    run_events = tracker.events
    return {
        "total_assets": total,
        "cache_hits": hits,
        "newly_indexed": indexed,
        "retried_assets": retried_assets,
        "errors": errors,
        "wall_seconds": wall_seconds,
        "this_run_api_calls": len(run_events),
        "this_run_total_tokens": sum(e.total_tokens for e in run_events),
        "this_run_cost_usd": round(sum(e.estimated_cost_usd for e in run_events), 6),
        "cumulative_api_calls": len(all_events),
        "cumulative_total_tokens": sum(e.total_tokens for e in all_events),
        "cumulative_cost_usd": round(sum(e.estimated_cost_usd for e in all_events), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or query the VLM media cache.")
    parser.add_argument("--index-all", action="store_true", help="Batch-index all media assets.")
    parser.add_argument("--max-workers", type=int, default=min(4, config.MAX_CONCURRENCY))
    args = parser.parse_args()
    if args.index_all:
        summary = index_all_media(max_workers=args.max_workers)
        print(json.dumps(summary, indent=2))
        return 0 if not summary["errors"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

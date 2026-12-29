"""
Per-recording audio provenance & split-integrity auditor for SALAMI-IA (and SongFormBench).
Implements Spec Section 10.2, 10.3, and 10.4:
  - Audits Internet Archive item-level licenseurl, rights, collection, and taper notes
    for EVERY underlying audio recording (not only SALAMI CC0 annotations).
  - Never labels recordings commercially clean without explicit commercial + ML-derivative
    rights evidence at source.
  - Verifies artist-grouped split disjointness, SHA256 duplicate checks, and Golden SALAMI-36 integrity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

IA_META_URL = "https://archive.org/metadata"


def _classify_ia_license(meta: dict[str, Any]) -> dict[str, Any]:
    md = meta.get("metadata") or {}
    lic_url = str(md.get("licenseurl") or "").strip()
    rights = str(md.get("rights") or "").strip()
    notes = str(md.get("notes") or "").strip()
    colls = md.get("collection") or []
    if isinstance(colls, str):
        colls = [colls]
    colls_low = [str(c).lower() for c in colls]
    combined = f"{lic_url} {rights} {notes}".lower()

    is_cc0_or_pd = (
        "publicdomain" in lic_url.lower()
        or "/zero/" in lic_url.lower()
        or "cc0" in combined
        or "public domain" in combined
    )
    has_nc = (
        "-nc" in lic_url.lower()
        or "noncommercial" in combined
        or "non-commercial" in combined
        or "non commercial" in combined
        or "no commercial" in combined
    )
    has_nd = (
        "-nd" in lic_url.lower()
        or "noderiv" in combined
        or "no deriv" in combined
        or "no-deriv" in combined
    )
    has_sa = (
        "-sa" in lic_url.lower()
        or "sharealike" in combined
        or "share-alike" in combined
    )
    is_etree = any("etree" in c or "livemusic" in c for c in colls_low)
    is_cc_by = "creativecommons.org/licenses/by/" in lic_url.lower() and not has_nc and not has_nd

    if is_cc0_or_pd and not has_nc and not has_nd:
        commercial_ok = True
        derivative_ok = True
        decision = "commercial_candidate_verified"
        reason = "Source item declares CC0/Public Domain."
    elif is_cc_by:
        commercial_ok = True
        derivative_ok = True
        decision = "commercial_candidate_with_attribution"
        reason = "Source item declares CC-BY (commercial + derivatives with attribution)."
    elif has_nc or has_nd:
        commercial_ok = False
        derivative_ok = not has_nd
        decision = "research_only_restricted"
        reason = f"Restrictive clause detected (NC={has_nc}, ND={has_nd})."
    elif is_etree or "taper" in combined or "trading" in combined or "for free" in combined:
        commercial_ok = False
        derivative_ok = False
        decision = "research_only_lma_unverified"
        reason = "Internet Archive Live Music Archive / taper-friendly recording lacks explicit commercial & ML-derivative clearance."
    elif not lic_url and not rights:
        commercial_ok = False
        derivative_ok = False
        decision = "research_only_missing_license"
        reason = "No licenseurl or rights statement on source item metadata."
    else:
        commercial_ok = False
        derivative_ok = False
        decision = "research_only_manual_review"
        reason = "Unclassified rights statement requires legal review before commercial training."

    return {
        "licenseurl": lic_url,
        "rights": rights[:300],
        "collections": colls,
        "commercial_ok": commercial_ok,
        "derivative_ok": derivative_ok,
        "attribution_required": is_cc_by or has_sa,
        "share_alike": has_sa,
        "decision": decision,
        "reason": reason,
    }


def _extract_ia_id(tr: dict[str, Any]) -> str | None:
    if tr.get("ia_id"):
        return str(tr["ia_id"])
    for key in ("legacy_url", "source_url", "audio_url"):
        val = str(tr.get(key) or "")
        m = re.search(r"archive\.org/download/([^/]+)/", val)
        if m:
            return m.group(1)
    # Fallback from filename if structured like <ia_id>_... or <song_id>_<ia_id>...
    rel = str(tr.get("audio_rel_path") or tr.get("audio_path") or "")
    name = Path(rel).name
    m2 = re.match(r"^\d+_([^/]+?)(?:_vbr)?\.(mp3|ogg|flac|wav)$", name, flags=re.IGNORECASE)
    if m2:
        # Remove trailing track fragment only when clearly identifiable
        return None
    return None


def _lookup_salami_ia_ids(data_root: Path) -> dict[str, str]:
    """Read SALAMI metadata CSV to map song_id -> Internet Archive identifier."""
    import csv

    out: dict[str, str] = {}
    meta_csv = data_root / "salami-data-public" / "metadata" / "metadata.csv"
    if not meta_csv.is_file():
        return out
    with open(meta_csv, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get("SONG_ID") or "").strip()
            src = str(row.get("SOURCE") or "").strip()
            if not sid:
                continue
            for col in ("FILE_LOCATION", "URL", "LINK", "NOTES"):
                val = str(row.get(col) or "")
                m = re.search(r"archive\.org/(?:download|details)/([^/\s?#]+)", val)
                if m:
                    out[sid] = m.group(1)
                    break
            if sid not in out and src.upper() == "IA":
                for val in row.values():
                    sv = str(val or "")
                    m = re.search(r"archive\.org/(?:download|details)/([^/\s?#]+)", sv)
                    if m:
                        out[sid] = m.group(1)
                        break
    return out


def _fetch_one_ia(args: tuple[str, str, Path]) -> tuple[str, dict[str, Any]]:
    sid, ia_id, cache_dir = args
    cp = cache_dir / f"{ia_id}.json"
    if cp.is_file():
        try:
            meta = json.loads(cp.read_text(encoding="utf-8"))
            return sid, {"ia_id": ia_id, "fetch_status": "cached", **_classify_ia_license(meta)}
        except Exception:
            pass
    try:
        r = requests.get(f"{IA_META_URL}/{ia_id}", timeout=12)
        if r.status_code != 200:
            return sid, {
                "ia_id": ia_id,
                "fetch_status": f"http_{r.status_code}",
                "commercial_ok": False,
                "derivative_ok": False,
                "attribution_required": False,
                "share_alike": False,
                "decision": "research_only_fetch_failed",
                "reason": f"Internet Archive metadata returned HTTP {r.status_code}.",
            }
        meta = r.json()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return sid, {"ia_id": ia_id, "fetch_status": "ok", **_classify_ia_license(meta)}
    except Exception as exc:
        return sid, {
            "ia_id": ia_id,
            "fetch_status": f"error:{type(exc).__name__}",
            "commercial_ok": False,
            "derivative_ok": False,
            "attribution_required": False,
            "share_alike": False,
            "decision": "research_only_fetch_failed",
            "reason": f"Metadata fetch failed: {type(exc).__name__}: {exc}",
        }


def run_audit(
    data_root: Path,
    dataset_manifest_path: Path | None,
    golden_splits_path: Path | None,
    out_path: Path,
    workers: int = 8,
) -> dict[str, Any]:
    salami_idx_p = data_root / "salami_ia_index.json"
    sfb_idx_p = data_root / "songformbench_index.json"
    salami_tracks = json.loads(salami_idx_p.read_text(encoding="utf-8")).get("tracks", []) if salami_idx_p.is_file() else []
    sfb_tracks = json.loads(sfb_idx_p.read_text(encoding="utf-8")).get("tracks", []) if sfb_idx_p.is_file() else []
    sid_to_ia = _lookup_salami_ia_ids(data_root)

    # Also build split map if dataset_manifest is supplied
    split_by_id: dict[str, str] = {}
    artist_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    sha_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    dup_shas: list[dict[str, Any]] = []
    if dataset_manifest_path and dataset_manifest_path.is_file():
        dm = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        seen_sha_map: dict[str, tuple[str, str]] = {}
        for tr in dm.get("tracks", []):
            sid = str(tr["song_id"])
            sp = str(tr.get("split") or "unknown")
            art = str(tr.get("artist") or "unknown").strip().lower()
            sh = str(tr.get("audio_sha256") or "").strip().lower()
            split_by_id[sid] = sp
            if sp in artist_by_split:
                artist_by_split[sp].add(art)
                if sh:
                    sha_by_split[sp].add(sh)
            if sh:
                if sh in seen_sha_map:
                    dup_shas.append({"sha256": sh, "a": seen_sha_map[sh], "b": (sid, sp)})
                else:
                    seen_sha_map[sh] = (sid, sp)

    artist_overlaps = {
        "train_val": sorted(artist_by_split["train"] & artist_by_split["val"]),
        "train_test": sorted(artist_by_split["train"] & artist_by_split["test"]),
        "val_test": sorted(artist_by_split["val"] & artist_by_split["test"]),
    }
    sha_overlaps = {
        "train_val": sorted(sha_by_split["train"] & sha_by_split["val"]),
        "train_test": sorted(sha_by_split["train"] & sha_by_split["test"]),
        "val_test": sorted(sha_by_split["val"] & sha_by_split["test"]),
    }

    golden_check: dict[str, Any] = {"present": False}
    if golden_splits_path and golden_splits_path.is_file():
        gs = json.loads(golden_splits_path.read_text(encoding="utf-8"))
        gtest = {str(x) for x in gs.get("test", [])}
        gval = {str(x) for x in gs.get("val", [])}
        leaked_to_train = [sid for sid in gtest if split_by_id.get(sid) == "train"]
        leaked_to_val = [sid for sid in gtest if split_by_id.get(sid) == "val"]
        val_leaked_to_train = [sid for sid in gval if split_by_id.get(sid) == "train"]
        golden_check = {
            "present": True,
            "golden_test_count": len(gtest),
            "golden_val_count": len(gval),
            "test_leaked_to_train": leaked_to_train,
            "test_leaked_to_val": leaked_to_val,
            "val_leaked_to_train": val_leaked_to_train,
            "pinned_ok": not (leaked_to_train or leaked_to_val or val_leaked_to_train),
        }

    # Audit every SALAMI-IA recording against Archive.org metadata
    cache_dir = out_path.parent / "ia_metadata_cache"
    jobs: list[tuple[str, str, Path]] = []
    missing_ia_id: list[str] = []
    for tr in salami_tracks:
        sid = str(tr["song_id"])
        ia_id = _extract_ia_id(tr) or sid_to_ia.get(sid)
        if ia_id:
            jobs.append((sid, ia_id, cache_dir))
        else:
            missing_ia_id.append(sid)

    ia_results: dict[str, dict[str, Any]] = {}
    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for sid, res in ex.map(_fetch_one_ia, jobs):
                ia_results[sid] = res

    records: list[dict[str, Any]] = []
    decision_counts: Counter[str] = Counter()
    for tr in salami_tracks:
        sid = str(tr["song_id"])
        res = ia_results.get(sid) or {
            "ia_id": None,
            "fetch_status": "missing_ia_id",
            "licenseurl": "",
            "rights": "",
            "commercial_ok": False,
            "derivative_ok": False,
            "attribution_required": False,
            "share_alike": False,
            "decision": "research_only_missing_ia_id",
            "reason": "No Internet Archive item identifier resolved for this SALAMI track.",
        }
        decision_counts[res["decision"]] += 1
        records.append({
            "song_id": sid,
            "source_dataset": "SALAMI_IA",
            "split": split_by_id.get(sid, "unknown"),
            "artist": str(tr.get("artist") or ""),
            "audio_sha256": str(tr.get("audio_sha256") or ""),
            **res,
        })

    for tr in sfb_tracks:
        sid = str(tr["song_id"])
        dec = "research_only_upstream_audio_unverified"
        decision_counts[dec] += 1
        records.append({
            "song_id": sid,
            "source_dataset": "SONGFORMBENCH",
            "subset": str(tr.get("subset") or "unknown"),
            "split": split_by_id.get(sid, "unknown"),
            "audio_sha256": str(tr.get("audio_sha256") or ""),
            "commercial_ok": False,
            "derivative_ok": False,
            "attribution_required": True,
            "share_alike": False,
            "decision": dec,
            "reason": "SongFormBench CC-BY-4.0 repo note does not clear upstream HarmonixSet/CN Pop audio rights for commercial training.",
        })

    salami_all_commercial = (
        len(salami_tracks) > 0
        and all(r["commercial_ok"] and r["derivative_ok"] for r in records if r["source_dataset"] == "SALAMI_IA")
    )
    payload = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "salami_ia_total": len(salami_tracks),
        "songformbench_total": len(sfb_tracks),
        "salami_ia_missing_ia_id_count": len(missing_ia_id),
        "decision_counts": dict(decision_counts),
        "salami_ia_all_commercial_verified": salami_all_commercial,
        "songformbench_commercial_verified": False,
        "recommended_salami_lane": "commercial_candidate" if salami_all_commercial else "research_only",
        "recommended_v030_multisource_lane": "research_only",
        "split_integrity": {
            "artist_overlaps": artist_overlaps,
            "sha256_overlaps": sha_overlaps,
            "duplicate_sha_pairs_count": len(dup_shas),
            "golden_salami_check": golden_check,
        },
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\porgan_data")
    ap.add_argument("--dataset-manifest", default=None)
    ap.add_argument("--golden-splits", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rep = run_audit(
        data_root=Path(args.data_root),
        dataset_manifest_path=Path(args.dataset_manifest) if args.dataset_manifest else None,
        golden_splits_path=Path(args.golden_splits) if args.golden_splits else None,
        out_path=Path(args.out),
        workers=args.workers,
    )
    print(json.dumps({
        "salami_ia_total": rep["salami_ia_total"],
        "songformbench_total": rep["songformbench_total"],
        "decision_counts": rep["decision_counts"],
        "salami_ia_all_commercial_verified": rep["salami_ia_all_commercial_verified"],
        "recommended_salami_lane": rep["recommended_salami_lane"],
        "recommended_v030_multisource_lane": rep["recommended_v030_multisource_lane"],
        "split_integrity": rep["split_integrity"],
    }, indent=2))


if __name__ == "__main__":
    main()

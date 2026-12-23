import glob
import hashlib
import os
from typing import Optional

TEMPLATE_EXT_TO_DAW: dict[str, tuple[str, str, bool]] = {
    ".npr": ("nuendo", "Nuendo (.npr)", True),
    ".cpr": ("cubase", "Cubase (.cpr)", True),
    ".flp": ("flstudio", "FL Studio (.flp)", True),
    ".als": ("ableton", "Ableton Live (.als)", True),
    ".rpp": ("reaper", "REAPER (.rpp)", True),
    ".dawproject": ("dawproject", "DAWproject (Studio One / Bitwig)", True),
    ".song": ("studio_one_song", "Studio One Legacy (.song)", False),
    ".tracktionedit": ("waveform", "Tracktion Waveform (.tracktionedit)", True),
    ".ardour": ("ardour", "Ardour / Harrison Mixbus (.ardour)", True),
}

IGNORED_WALK_DIRS: set[str] = {
    "backup",
    "backups",
    "audio",
    "images",
    "edits",
    "fade files",
    ".git",
    "node_modules",
    "__pycache__",
    ".brain",
}


def get_standard_template_dirs() -> list[tuple[str, str, str]]:
    """Return standard DAW template folders as (dir_path, source_kind, folder_hint)."""
    dirs: list[tuple[str, str, str]] = []
    home = os.path.expanduser("~")
    docs = os.path.join(home, "Documents")
    appdata = os.environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming")
    localappdata = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")

    # Steinberg Nuendo / Cubase user templates
    for base in (os.path.join(appdata, "Steinberg"), os.path.join(docs, "Steinberg")):
        if os.path.isdir(base):
            for pt in sorted(glob.glob(os.path.join(base, "*", "Project Templates"))):
                if os.path.isdir(pt):
                    parent_name = os.path.basename(os.path.dirname(pt))
                    dirs.append((pt, "user", f"{parent_name} / Project Templates"))

    user_candidates = [
        (os.path.join(docs, "Image-Line", "FL Studio", "Projects", "Templates"), "FL Studio / Templates"),
        (os.path.join(docs, "Ableton", "User Library", "Templates"), "Ableton / User Templates"),
        (os.path.join(appdata, "REAPER", "ProjectTemplates"), "REAPER / ProjectTemplates"),
        (os.path.join(docs, "Studio One", "Templates"), "Studio One / Templates"),
        (os.path.join(docs, "Bitwig Studio", "Templates"), "Bitwig / Templates"),
        (os.path.join(appdata, "Tracktion", "Waveform", "Templates"), "Waveform / Templates"),
    ]
    for dpath, hint in user_candidates:
        if os.path.isdir(dpath):
            dirs.append((dpath, "user", hint))

    for ard_dir in sorted(glob.glob(os.path.join(localappdata, "Ardour*", "templates"))):
        if os.path.isdir(ard_dir):
            dirs.append((ard_dir, "user", "Ardour / templates"))

    # Factory templates (e.g. FL Studio bundled templates)
    for pf in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        if not pf:
            continue
        for fl_tmpl in sorted(glob.glob(os.path.join(pf, "Image-Line", "FL Studio*", "Data", "Templates"))):
            if os.path.isdir(fl_tmpl):
                ver = os.path.basename(os.path.dirname(os.path.dirname(fl_tmpl)))
                dirs.append((fl_tmpl, "factory", f"{ver} / Factory Templates"))

    return dirs


def _is_ignored_template_filename(fname: str) -> bool:
    low = fname.lower()
    if low.endswith(".bak"):
        return True
    stem, _ = os.path.splitext(low)
    return stem.endswith("_organized") or stem.endswith("_gainstaged")


def _build_template_entry(
    file_path: str,
    source: str,
    folder_hint: str,
) -> Optional[dict]:
    ap = os.path.abspath(file_path)
    if not os.path.isfile(ap):
        return None
    fname = os.path.basename(ap)
    if _is_ignored_template_filename(fname):
        return None
    stem, ext = os.path.splitext(fname)
    ext_low = ext.lower()
    meta = TEMPLATE_EXT_TO_DAW.get(ext_low)
    if meta is None:
        return None
    daw_id, daw_label, writable = meta
    try:
        st = os.stat(ap)
        size_bytes = int(st.st_size)
        modified_ts = float(st.st_mtime)
    except OSError:
        size_bytes = 0
        modified_ts = 0.0

    tid = hashlib.sha1(os.path.normcase(ap).encode("utf-8")).hexdigest()[:12]
    return {
        "id": tid,
        "name": stem,
        "filename": fname,
        "daw_id": daw_id,
        "daw_label": daw_label,
        "ext": ext_low,
        "path": ap,
        "source": source,
        "folder_hint": folder_hint,
        "size_bytes": size_bytes,
        "modified_ts": modified_ts,
        "writable": writable,
    }


def discover_daw_templates(
    custom_dirs: Optional[list[str]] = None,
    pinned_files: Optional[list[str]] = None,
    include_factory: bool = False,
) -> dict:
    """Discover native DAW template files from standard DAW folders, custom folders, and pinned files."""
    rank_map = {"pinned": 0, "custom": 1, "user": 2, "factory": 3}
    found: dict[str, dict] = {}
    scanned_dirs: list[str] = []
    scanned_norm: set[str] = set()

    def _add_scanned_dir(ap_dir: str):
        nk = os.path.normcase(ap_dir)
        if nk not in scanned_norm:
            scanned_norm.add(nk)
            scanned_dirs.append(ap_dir)

    def _add_candidate(path_str: str, source: str, hint: str):
        entry = _build_template_entry(path_str, source, hint)
        if not entry:
            return
        nk = os.path.normcase(entry["path"])
        prev = found.get(nk)
        if prev is None or rank_map.get(source, 9) < rank_map.get(prev["source"], 9):
            found[nk] = entry

    # 1. Pinned individual template files
    for pf in pinned_files or []:
        if pf and os.path.isfile(pf):
            _add_candidate(pf, "pinned", os.path.basename(os.path.dirname(os.path.abspath(pf))) or "Custom File")

    # 2. Custom template folders
    for cdir in custom_dirs or []:
        if not cdir:
            continue
        ap_dir = os.path.abspath(cdir)
        if os.path.isdir(ap_dir):
            _add_scanned_dir(ap_dir)
            hint = os.path.basename(ap_dir) or ap_dir
            for root, dirnames, files in os.walk(ap_dir):
                dirnames[:] = [d for d in dirnames if d.lower() not in IGNORED_WALK_DIRS]
                for fn in files:
                    _add_candidate(os.path.join(root, fn), "custom", hint)

    # 3. Standard user & optional factory folders
    for sdir, src_kind, hint in get_standard_template_dirs():
        if src_kind == "factory" and not include_factory:
            continue
        ap_dir = os.path.abspath(sdir)
        _add_scanned_dir(ap_dir)
        for root, dirnames, files in os.walk(ap_dir):
            dirnames[:] = [d for d in dirnames if d.lower() not in IGNORED_WALK_DIRS]
            for fn in files:
                _add_candidate(os.path.join(root, fn), src_kind, hint)

    items = list(found.values())
    items.sort(key=lambda x: (rank_map.get(x["source"], 9), x["daw_id"], x["name"].lower()))
    return {
        "templates": items,
        "scanned_dirs": scanned_dirs,
    }

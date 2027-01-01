import contextvars
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BusDef:
    name: str
    nuendo_color: int
    ableton_color: int
    reaper_rgb: tuple[int, int, int]
    hex_color: str


BUS_DEFINITIONS: list[BusDef] = [
    BusDef("DRUM BUS", 1, 10, (232, 122, 36), "#E87A24"),
    BusDef("PERCUSSION BUS", 2, 11, (217, 119, 6), "#D97706"),
    BusDef("BASS BUS", 3, 20, (46, 158, 107), "#2E9E6B"),
    BusDef("GUITAR BUS", 6, 39, (59, 130, 246), "#3B82F6"),
    BusDef("KEY BUS", 7, 53, (139, 92, 246), "#8B5CF6"),
    BusDef("SYNTH BUS", 8, 55, (168, 85, 247), "#A855F7"),
    BusDef("STRINGS BUS", 9, 60, (236, 72, 153), "#EC4899"),
    BusDef("BRASS BUS", 4, 13, (245, 158, 11), "#F59E0B"),
    BusDef("WOODWINDS BUS", 5, 31, (6, 182, 212), "#06B6D4"),
    BusDef("CHOIR BUS", 10, 62, (244, 114, 182), "#F472B6"),
    BusDef("WORLD BUS", 12, 24, (132, 204, 22), "#84CC16"),
    BusDef("FX BUS", 11, 66, (20, 184, 166), "#14B8A6"),
]

VOCAL_BUS_DEF = BusDef("VOCAL BUS", 14, 1, (239, 68, 68), "#EF4444")

BUS_BY_NAME: dict[str, BusDef] = {b.name: b for b in BUS_DEFINITIONS + [VOCAL_BUS_DEF]}
_BUILTIN_NAMES: set[str] = set(BUS_BY_NAME.keys())

_NUENDO_PALETTE: list[tuple[int, tuple[int, int, int]]] = [
    (1, (232, 122, 36)),
    (2, (217, 119, 6)),
    (3, (46, 158, 107)),
    (4, (245, 158, 11)),
    (5, (6, 182, 212)),
    (6, (59, 130, 246)),
    (7, (139, 92, 246)),
    (8, (168, 85, 247)),
    (9, (236, 72, 153)),
    (10, (244, 114, 182)),
    (11, (20, 184, 166)),
    (12, (132, 204, 22)),
    (13, (99, 102, 241)),
    (14, (239, 68, 68)),
    (15, (148, 163, 184)),
    (16, (226, 232, 240)),
]

_ABLETON_PALETTE: list[tuple[int, tuple[int, int, int]]] = [
    (1, (239, 68, 68)),
    (10, (232, 122, 36)),
    (11, (217, 119, 6)),
    (13, (245, 158, 11)),
    (20, (46, 158, 107)),
    (24, (132, 204, 22)),
    (31, (6, 182, 212)),
    (39, (59, 130, 246)),
    (53, (139, 92, 246)),
    (55, (168, 85, 247)),
    (60, (236, 72, 153)),
    (62, (244, 114, 182)),
    (66, (20, 184, 166)),
]

_ACTIVE_BUS_OVERRIDES: contextvars.ContextVar[Optional[dict[str, Optional[str]]]] = contextvars.ContextVar(
    "daw_bus_overrides", default=None
)
_ACTIVE_BUS_SESSION: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "daw_bus_session", default=None
)
_ACTIVE_EXCLUDED_TRACKS: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "daw_excluded_tracks", default=None
)


def is_track_excluded(name: str) -> bool:
    """Return True if *name* is explicitly excluded within the active bus_override_scope."""
    excluded = _ACTIVE_EXCLUDED_TRACKS.get()
    if not excluded:
        return False
    k_raw = (name or "").strip().lower()
    k_norm = _norm_override_key(name)
    return k_raw in excluded or k_norm in excluded


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = (hex_color or "").strip().lstrip("#")
    if len(cleaned) == 3 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) == 6 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    return (96, 205, 255)


def _normalize_hex(hex_color: str) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return f"#{r:02X}{g:02X}{b:02X}"


def _nearest_palette_idx(rgb: tuple[int, int, int], palette: list[tuple[int, tuple[int, int, int]]]) -> int:
    r, g, b = rgb
    best_idx = palette[0][0]
    best_dist = 1 << 30
    for idx, (pr, pg, pb) in palette:
        dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def rgb_to_nuendo_color(rgb: tuple[int, int, int]) -> int:
    return _nearest_palette_idx(rgb, _NUENDO_PALETTE)


def rgb_to_ableton_color(rgb: tuple[int, int, int]) -> int:
    return _nearest_palette_idx(rgb, _ABLETON_PALETTE)


def make_bus_def(name: str, hex_color: str) -> BusDef:
    norm_hex = _normalize_hex(hex_color)
    rgb = hex_to_rgb(norm_hex)
    return BusDef(
        name=name,
        nuendo_color=rgb_to_nuendo_color(rgb),
        ableton_color=rgb_to_ableton_color(rgb),
        reaper_rgb=rgb,
        hex_color=norm_hex,
    )


def _norm_override_key(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", (name or "").strip()).lower()


def _clean_keywords(raw_kw) -> list[str]:
    if not isinstance(raw_kw, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_kw:
        s = str(item or "").strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _build_session(custom_buses: Optional[list[dict]]) -> Optional[dict]:
    if not custom_buses:
        return None

    by_id: dict[str, dict] = {}
    custom_entries: list[dict] = []
    for item in custom_buses:
        if not isinstance(item, dict):
            continue
        bid = str(item.get("id") or "").strip()
        bname = str(item.get("name") or "").strip()
        if not bname:
            continue
        if bid in _BUILTIN_NAMES and not bool(item.get("isCustom")) and bid not in by_id:
            by_id[bid] = item
        elif bool(item.get("isCustom")) or (bid and bid not in _BUILTIN_NAMES):
            custom_entries.append(item)

    non_vocal_defs: list[BusDef] = []
    vocal_def: BusDef = VOCAL_BUS_DEF
    by_name: dict[str, BusDef] = {}
    enabled_canon: dict[str, BusDef] = {}
    meta: list[dict] = []
    builtin_kw_rules: list[tuple[str, re.Pattern[str]]] = []
    custom_kw_rules: list[tuple[str, re.Pattern[str]]] = []

    for b in BUS_DEFINITIONS + [VOCAL_BUS_DEF]:
        cfg = by_id.get(b.name)
        is_vocal = b.name == VOCAL_BUS_DEF.name
        is_enabled = True if (cfg is None or b.name == "FX BUS") else bool(cfg.get("enabled", True))
        target_name = str(cfg.get("name") or "").strip() if cfg else b.name
        if not target_name:
            target_name = b.name
        target_hex = _normalize_hex(str(cfg.get("hex_color") or b.hex_color)) if cfg else b.hex_color
        kws = _clean_keywords(cfg.get("keywords")) if cfg else []

        if target_name == b.name and target_hex == b.hex_color:
            bdef = b
        else:
            bdef = make_bus_def(target_name, target_hex)

        meta.append(
            {
                "id": b.name,
                "name": bdef.name,
                "hex_color": bdef.hex_color,
                "is_custom": False,
                "enabled": is_enabled,
                "keywords": kws,
            }
        )
        if is_enabled:
            enabled_canon[b.name] = bdef
            by_name[bdef.name] = bdef
            if kws:
                builtin_kw_rules.append((bdef.name, _compile_keywords(kws)))
            if is_vocal:
                vocal_def = bdef
            else:
                non_vocal_defs.append(bdef)
        elif is_vocal:
            vocal_def = bdef

    # Insert custom buses right before FX BUS (catch-all)
    fx_idx = next((i for i, d in enumerate(non_vocal_defs) if d.name == enabled_canon["FX BUS"].name), len(non_vocal_defs))
    insert_at = fx_idx
    for item in custom_entries:
        cname = str(item.get("name") or "").strip()
        if not cname or cname in by_name:
            continue
        chex = _normalize_hex(str(item.get("hex_color") or "#60CDFF"))
        is_enabled = bool(item.get("enabled", True))
        kws = _clean_keywords(item.get("keywords"))
        bdef = make_bus_def(cname, chex)
        cid = str(item.get("id") or f"custom_{cname}")
        meta.append(
            {
                "id": cid,
                "name": bdef.name,
                "hex_color": bdef.hex_color,
                "is_custom": True,
                "enabled": is_enabled,
                "keywords": kws,
            }
        )
        if is_enabled:
            by_name[bdef.name] = bdef
            if kws:
                custom_kw_rules.append((bdef.name, _compile_keywords(kws)))
            non_vocal_defs.insert(insert_at, bdef)
            insert_at += 1

    # Canonical fallback mapping (when a built-in Bus is disabled or renamed)
    fx_active_name = enabled_canon["FX BUS"].name
    fallback_chain = {
        "PERCUSSION BUS": "DRUM BUS",
        "SYNTH BUS": "KEY BUS",
    }
    canonical_map: dict[str, Optional[str]] = {}
    for b in BUS_DEFINITIONS + [VOCAL_BUS_DEF]:
        if b.name in enabled_canon:
            canonical_map[b.name] = enabled_canon[b.name].name
        elif b.name == VOCAL_BUS_DEF.name:
            canonical_map[b.name] = None
        else:
            parent = fallback_chain.get(b.name)
            if parent and parent in enabled_canon:
                canonical_map[b.name] = enabled_canon[parent].name
            else:
                canonical_map[b.name] = fx_active_name

    all_known_names = set(_BUILTIN_NAMES) | set(by_name.keys()) | {m["name"] for m in meta}
    return {
        "defs": non_vocal_defs,
        "vocal_def": vocal_def,
        "vocal_enabled": VOCAL_BUS_DEF.name in enabled_canon,
        "by_name": by_name,
        "canonical_map": canonical_map,
        "all_known_names": all_known_names,
        "meta": meta,
        "custom_keyword_rules": custom_kw_rules + builtin_kw_rules,
    }


@contextmanager
def bus_override_scope(
    overrides: Optional[dict[str, Optional[str]]] = None,
    custom_buses: Optional[list[dict]] = None,
    excluded_tracks: Optional[list[str]] = None,
):
    """Temporarily apply custom Bus definitions, excluded tracks, and track-level Bus overrides within this context."""
    session = _build_session(custom_buses)
    session_token = _ACTIVE_BUS_SESSION.set(session) if session is not None else None

    override_token = None
    excluded_token = None
    try:
        if excluded_tracks:
            excl_set: set[str] = set()
            for item in excluded_tracks:
                if not item:
                    continue
                s = str(item)
                excl_set.add(s.strip().lower())
                excl_set.add(_norm_override_key(s))
            if excl_set:
                excluded_token = _ACTIVE_EXCLUDED_TRACKS.set(excl_set)
        if overrides:
            active_session = _ACTIVE_BUS_SESSION.get()
            by_name = active_session["by_name"] if active_session else dict(BUS_BY_NAME)
            canon_map = active_session["canonical_map"] if active_session else {}
            normalized: dict[str, Optional[str]] = {}

            for k, v in overrides.items():
                if not k:
                    continue
                val: Optional[str]
                if v is None or v == "" or v == "UNGROUPED":
                    val = None
                else:
                    target = str(v).strip()
                    if target in by_name:
                        val = target
                    elif target in canon_map and canon_map[target]:
                        val = canon_map[target]
                    else:
                        # Auto-register custom bus name referenced in overrides
                        bdef = make_bus_def(target, "#60CDFF")
                        if active_session is None:
                            active_session = _build_session([])
                        if active_session is not None:
                            active_session["by_name"][bdef.name] = bdef
                            active_session["all_known_names"].add(bdef.name)
                            if bdef.name != active_session["vocal_def"].name and all(
                                d.name != bdef.name for d in active_session["defs"]
                            ):
                                active_session["defs"].append(bdef)
                        val = bdef.name
                normalized[k.strip().lower()] = val
                normalized[_norm_override_key(k)] = val

            if active_session is not None and session is None:
                session_token = _ACTIVE_BUS_SESSION.set(active_session)
            override_token = _ACTIVE_BUS_OVERRIDES.set(normalized)
        yield
    finally:
        if excluded_token is not None:
            _ACTIVE_EXCLUDED_TRACKS.reset(excluded_token)
        if override_token is not None:
            _ACTIVE_BUS_OVERRIDES.reset(override_token)
        if session_token is not None:
            _ACTIVE_BUS_SESSION.reset(session_token)


def get_active_bus_definitions(group_vocals: bool = False) -> list[BusDef]:
    session = _ACTIVE_BUS_SESSION.get()
    if session is None:
        return list(BUS_DEFINITIONS) + ([VOCAL_BUS_DEF] if group_vocals else [])
    defs = list(session["defs"])
    if group_vocals and session.get("vocal_enabled", True):
        defs.append(session["vocal_def"])
    return defs


def get_active_bus_map() -> dict[str, BusDef]:
    session = _ACTIVE_BUS_SESSION.get()
    if session is None:
        return dict(BUS_BY_NAME)
    return dict(session["by_name"])


def get_all_known_bus_names() -> set[str]:
    session = _ACTIVE_BUS_SESSION.get()
    if session is None:
        return set(_BUILTIN_NAMES)
    return set(session["all_known_names"])


def get_active_vocal_bus_name() -> str:
    session = _ACTIVE_BUS_SESSION.get()
    if session is None:
        return VOCAL_BUS_DEF.name
    return session["vocal_def"].name


def list_bus_definitions() -> list[dict]:
    session = _ACTIVE_BUS_SESSION.get()
    if session is None:
        return [
            {
                "id": b.name,
                "name": b.name,
                "hex_color": b.hex_color,
                "is_custom": False,
                "enabled": True,
            }
            for b in BUS_DEFINITIONS + [VOCAL_BUS_DEF]
        ]
    return list(session["meta"])


def _compile_keywords(words: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(w).replace(r"\ ", r"[\s_-]+") for w in words]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


_CHOIR_RE = _compile_keywords(
    [
        "choir",
        "choirs",
        "choral",
        "chant",
        "soprano",
        "mezzo",
        "contralto",
        "baritone",
        "opera",
        "gregorian",
        "vocal pad",
        "alto voice",
        "tenor voice",
    ]
)
_EXPLICIT_VOCAL_RE = _compile_keywords(
    [
        "vocal",
        "vocals",
        "vox",
        "bgv",
        "backing",
        "harmony",
        "adlib",
        "adlibs",
        "spoken",
        "narration",
        "dialogue",
        "lead vox",
        "main vox",
    ]
)
_FALLBACK_VOCAL_RE = _compile_keywords(["rap", "doub", "double"])
_DRUM_RE = _compile_keywords(
    [
        "kick",
        "comp kick",
        "snare",
        "rim",
        "rimshot",
        "clap",
        "hihat",
        "hi hat",
        "hat",
        "hh",
        "tom",
        "toms",
        "oh",
        "overhead",
        "overheads",
        "room",
        "cymbal",
        "crash",
        "ride",
        "china",
        "splash",
        "drum",
        "drums",
        "top loop",
        "drum reverb",
        "drum bus",
    ]
)
_PERC_RE = _compile_keywords(
    [
        "perc",
        "percussion",
        "shaker",
        "tamb",
        "tambourine",
        "conga",
        "congas",
        "bongo",
        "bongos",
        "cajon",
        "timbale",
        "timbales",
        "cowbell",
        "claves",
        "clave",
        "woodblock",
        "triangle",
        "maraca",
        "maracas",
        "cabasa",
        "darbuka",
        "djembe",
        "taiko",
        "timpani",
        "chimes",
        "glockenspiel",
        "tubular",
        "castanet",
        "guiro",
        "snap",
        "snaps",
        "finger snap",
        "agogo",
        "surdo",
        "pandeiro",
        "tabla",
    ]
)
_BASS_RE = _compile_keywords(
    ["bass", "sub", "sub bass", "808", "contrabass", "double bass", "upright", "synth bass", "reese", "bassline", "slap bass", "fretless"]
)
_WOODWINDS_RE = _compile_keywords(
    [
        "woodwind",
        "woodwinds",
        "winds",
        "flute",
        "piccolo",
        "clarinet",
        "oboe",
        "bassoon",
        "contrabassoon",
        "sax",
        "saxophone",
        "alto sax",
        "tenor sax",
        "soprano sax",
        "baritone sax",
        "recorder",
        "pan flute",
        "panpipe",
        "shakuhachi",
        "duduk",
        "harmonica",
        "whistle",
        "tin whistle",
        "bagpipe",
        "english horn",
        "cor anglais",
        "ocarina",
    ]
)
_BRASS_RE = _compile_keywords(
    [
        "brass",
        "trumpet",
        "trumpets",
        "trombone",
        "trombones",
        "horn",
        "horns",
        "french horn",
        "tuba",
        "flugelhorn",
        "cornet",
        "euphonium",
        "fanfare",
        "sousaphone",
        "brass section",
    ]
)
_SYNTH_RE = _compile_keywords(
    [
        "synth",
        "synths",
        "pad",
        "pads",
        "arp",
        "arpeggio",
        "pluck",
        "plucks",
        "saw",
        "supersaw",
        "acid",
        "modular",
        "moog",
        "juno",
        "prophet",
        "serum",
        "drone",
        "atmos",
        "atmosphere",
        "texture",
        "wobble",
        "polysynth",
        "lead synth",
        "synth lead",
        "sub pad",
        "analog",
        "fm synth",
        "wavetable",
    ]
)
_KEY_RE = _compile_keywords(
    [
        "piano",
        "piano r",
        "grand piano",
        "upright piano",
        "ep",
        "e-piano",
        "electric piano",
        "rhodes",
        "wurli",
        "wurlitzer",
        "key",
        "keys",
        "keyboard",
        "organ",
        "hammond",
        "b3",
        "clav",
        "clavinet",
        "harpsichord",
        "celesta",
        "bell",
        "bells",
        "mallet",
        "mallets",
        "marimba",
        "vibraphone",
        "xylophone",
    ]
)
_WORLD_RE = _compile_keywords(
    [
        "sitar",
        "erhu",
        "koto",
        "shamisen",
        "guzheng",
        "pipa",
        "dan tranh",
        "dan bau",
        "sao truc",
        "oud",
        "kalimba",
        "didgeridoo",
        "accordion",
        "banjo",
        "mandolin",
        "ukulele",
        "uke",
        "bouzouki",
        "balalaika",
        "zither",
        "yangqin",
        "santoor",
        "kora",
        "mbira",
        "ethnic",
        "folk",
        "world",
    ]
)
_GUITAR_RE = _compile_keywords(
    [
        "guitar",
        "guitars",
        "gtr",
        "ag",
        "ag fx",
        "ag mel",
        "eg",
        "strum",
        "slow strum",
        "clean",
        "reverse clean",
        "dist g",
        "crunch",
        "lead",
        "lead gtr",
        "ink",
        "slide g",
        "acoustic",
        "electric",
        "riff",
        "solo g",
        "nylon",
        "tele",
        "strat",
        "les paul",
        "power chord",
        "palm mute",
    ]
)
_STRINGS_RE = _compile_keywords(
    [
        "string",
        "strings",
        "violin",
        "violins",
        "viola",
        "violas",
        "cello",
        "cellos",
        "harp",
        "spicc",
        "spiccato",
        "stacc",
        "staccato",
        "legato",
        "pizz",
        "pizzicato",
        "tremolo",
        "orch",
        "orchestra",
        "orchestral",
        "ensemble",
        "chamber",
        "quartet",
    ]
)


def _classify_canonical(name: str, group_vocals: bool) -> Optional[str]:
    norm = re.sub(r"[-_]+", " ", name).strip()
    if _CHOIR_RE.search(norm):
        return "CHOIR BUS"
    if _EXPLICIT_VOCAL_RE.search(norm):
        return VOCAL_BUS_DEF.name if group_vocals else None
    if _DRUM_RE.search(norm):
        return "DRUM BUS"
    if _PERC_RE.search(norm):
        return "PERCUSSION BUS"
    if _BASS_RE.search(norm):
        return "BASS BUS"
    if _WOODWINDS_RE.search(norm):
        return "WOODWINDS BUS"
    if _BRASS_RE.search(norm):
        return "BRASS BUS"
    if _SYNTH_RE.search(norm):
        return "SYNTH BUS"
    if _KEY_RE.search(norm):
        return "KEY BUS"
    if _WORLD_RE.search(norm):
        return "WORLD BUS"
    if _GUITAR_RE.search(norm):
        return "GUITAR BUS"
    if _STRINGS_RE.search(norm):
        return "STRINGS BUS"
    if _FALLBACK_VOCAL_RE.search(norm):
        return VOCAL_BUS_DEF.name if group_vocals else None
    return "FX BUS"


def classify_track(name: str, group_vocals: bool = False) -> Optional[str]:
    """
    Classify a track name into one of the active instrument Bus folders (or None for ungrouped Vocal).
    Respects active track overrides and custom Bus definitions when inside bus_override_scope().
    """
    if is_track_excluded(name):
        return None
    overrides = _ACTIVE_BUS_OVERRIDES.get()
    if overrides:
        k_raw = (name or "").strip().lower()
        k_norm = _norm_override_key(name)
        if k_raw in overrides:
            return overrides[k_raw]
        if k_norm in overrides:
            return overrides[k_norm]

    session = _ACTIVE_BUS_SESSION.get()
    if session is not None:
        kw_rules = session.get("custom_keyword_rules") or []
        if kw_rules:
            norm = re.sub(r"[-_]+", " ", (name or "")).strip()
            for bus_name, pat in kw_rules:
                if pat.search(norm):
                    return bus_name

    canon = _classify_canonical(name, group_vocals)
    if canon is None:
        return None
    if session is not None:
        return session["canonical_map"].get(canon, canon)
    return canon


def reaper_color_int(rgb: tuple[int, int, int]) -> int:
    r, g, b = rgb
    return 0x01000000 | (b << 16) | (g << 8) | r

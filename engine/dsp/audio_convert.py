import array
import hashlib
import math
import os
import shutil
import struct
import subprocess
import tempfile
from typing import Optional

SUPPORTED_AUDIO_EXTS: tuple[str, ...] = (
    ".wav",
    ".aif",
    ".aiff",
    ".aifc",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".caf",
    ".w64",
)
AIFF_EXTS: tuple[str, ...] = (".aif", ".aiff", ".aifc")


def is_supported_audio_file(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    _, ext = os.path.splitext(path)
    return ext.lower() in SUPPORTED_AUDIO_EXTS


def _parse_wav_header_raw(f) -> Optional[tuple[int, int, int, int, int, int, int]]:
    """Lightweight local RIFF/RF64 WAVE header parser returning (afmt, nch, sr, ba, bps, data_off, data_sz)."""
    f.seek(0, 2)
    fsz = f.tell()
    if fsz < 44:
        return None
    f.seek(0)
    riff = f.read(12)
    if riff[0:4] not in (b"RIFF", b"RF64") or riff[8:12] != b"WAVE":
        return None

    is_rf64 = riff[0:4] == b"RF64"
    ds64_data_sz = None
    fmt_tuple = None
    data_off = None
    data_sz = None

    pos = 12
    while pos + 8 <= fsz:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        cid, csz = struct.unpack("<4sI", hdr)
        if cid == b"ds64" and csz >= 16:
            ds_raw = f.read(16)
            _, ds64_data_sz = struct.unpack("<QQ", ds_raw)
        elif cid == b"fmt " and csz >= 16:
            fmt_raw = f.read(min(csz, 40))
            afmt, nch, sr, _br, ba, bps = struct.unpack("<HHIIHH", fmt_raw[:16])
            if afmt == 0xFFFE and len(fmt_raw) >= 26:
                afmt = struct.unpack("<H", fmt_raw[24:26])[0]
            fmt_tuple = (afmt, nch, sr, ba, bps)
        elif cid == b"data":
            data_off = pos + 8
            data_sz = ds64_data_sz if (is_rf64 and csz == 0xFFFFFFFF and ds64_data_sz is not None) else csz
            data_sz = min(data_sz, fsz - data_off)
            break
        pos += 8 + csz + (csz & 1)

    if fmt_tuple is None or data_off is None or data_sz is None:
        return None
    afmt, nch, sr, ba, bps = fmt_tuple
    if sr <= 0 or nch <= 0 or ba <= 0 or afmt not in (1, 3):
        return None
    if bps not in (16, 24, 32, 64):
        return None
    return afmt, nch, sr, ba, bps, data_off, data_sz


def needs_wav_conversion(path: str) -> bool:
    """Return True if path is a supported non-WAV audio file or an unreadable/compressed WAV."""
    if not path or not os.path.isfile(path):
        return False
    _, ext = os.path.splitext(path)
    ext_low = ext.lower()
    if ext_low not in SUPPORTED_AUDIO_EXTS:
        return False
    if ext_low != ".wav":
        return True
    try:
        with open(path, "rb") as f:
            return _parse_wav_header_raw(f) is None
    except OSError:
        return True


def _decode_ieee_extended(b10: bytes) -> float:
    """Decode 80-bit IEEE 754 big-endian extended float (AIFF sample rate)."""
    if len(b10) < 10:
        return 0.0
    expon, hi_mant, lo_mant = struct.unpack(">HII", b10[:10])
    if expon == 0 and hi_mant == 0 and lo_mant == 0:
        return 0.0
    sign = -1.0 if (expon & 0x8000) else 1.0
    expon &= 0x7FFF
    if expon == 0x7FFF:
        return 0.0
    expon -= 16383
    mant = (hi_mant * 4294967296.0 + lo_mant) / 9223372036854775808.0
    val = sign * math.ldexp(mant, expon)
    return val if math.isfinite(val) else 0.0


def parse_aiff_header(f) -> Optional[dict]:
    """Parse AIFF / AIFC COMM and SSND chunks. Returns metadata dict or None."""
    f.seek(0, 2)
    fsz = f.tell()
    if fsz < 12:
        return None
    f.seek(0)
    hdr = f.read(12)
    if hdr[0:4] != b"FORM" or hdr[8:12] not in (b"AIFF", b"AIFC"):
        return None
    form_type = hdr[8:12].decode("ascii", errors="replace")

    comm: Optional[dict] = None
    ssnd_off: Optional[int] = None
    ssnd_sz: Optional[int] = None

    pos = 12
    while pos + 8 <= fsz:
        f.seek(pos)
        ch = f.read(8)
        if len(ch) < 8:
            break
        cid, csz = struct.unpack(">4sI", ch)
        if cid == b"COMM" and csz >= 18:
            raw = f.read(min(csz, 64))
            nch, total_frames, bps = struct.unpack(">hIh", raw[:8])
            sr = _decode_ieee_extended(raw[8:18])
            comp = b"NONE"
            if form_type == "AIFC" and len(raw) >= 22:
                comp = raw[18:22]
            comm = {
                "channels": int(nch),
                "total_frames": int(total_frames),
                "bps": int(bps),
                "sr": int(round(sr)) if sr > 0 else 0,
                "comp": comp,
                "form_type": form_type,
            }
        elif cid == b"SSND" and csz >= 8:
            raw_ss = f.read(8)
            ss_offset, _blk = struct.unpack(">II", raw_ss)
            ssnd_off = pos + 8 + 8 + ss_offset
            avail = max(0, min(csz - 8 - ss_offset, fsz - ssnd_off))
            ssnd_sz = avail
        pos += 8 + csz + (csz & 1)

    if comm is None or ssnd_off is None or ssnd_sz is None:
        return None
    if comm["channels"] <= 0 or comm["sr"] <= 0 or comm["bps"] not in (8, 16, 24, 32, 64):
        return None

    bytes_per_sample = comm["bps"] // 8
    ba = comm["channels"] * bytes_per_sample
    max_frames_by_bytes = ssnd_sz // ba if ba > 0 else 0
    frames = min(comm["total_frames"], max_frames_by_bytes) if comm["total_frames"] > 0 else max_frames_by_bytes
    if frames <= 0:
        return None

    comp = comm["comp"]
    is_float = comp in (b"fl32", b"FL32", b"fl64", b"FL64")
    afmt = 3 if is_float else 1
    return {
        "afmt": afmt,
        "channels": comm["channels"],
        "sr": comm["sr"],
        "block_align": ba,
        "bps": comm["bps"],
        "total_frames": frames,
        "duration": frames / float(comm["sr"]),
        "data_off": ssnd_off,
        "data_sz": frames * ba,
        "comp": comp,
    }


def _write_wav_header(f, afmt: int, nch: int, sr: int, bps: int, data_sz: int) -> None:
    ba = nch * (bps // 8)
    byte_rate = sr * ba
    riff_sz = 36 + data_sz
    f.write(b"RIFF")
    f.write(struct.pack("<I", min(0xFFFFFFFF, riff_sz)))
    f.write(b"WAVE")
    f.write(b"fmt ")
    f.write(struct.pack("<IHHIIHH", 16, afmt, nch, sr, byte_rate, ba, bps))
    f.write(b"data")
    f.write(struct.pack("<I", min(0xFFFFFFFF, data_sz)))


def _convert_aiff_to_wav_pure(src_path: str, dst_path: str) -> bool:
    """Convert uncompressed AIFF/AIFC (PCM 8/16/24/32 BE/LE, float32/64) to WAV in pure Python."""
    with open(src_path, "rb") as fin:
        info = parse_aiff_header(fin)
        if info is None:
            return False
        comp = info["comp"]
        if comp not in (b"NONE", b"twos", b"sowt", b"fl32", b"FL32", b"fl64", b"FL64"):
            return False

        in_bps = info["bps"]
        nch = info["channels"]
        sr = info["sr"]
        in_ba = info["block_align"]
        frames = info["total_frames"]
        in_data_sz = info["data_sz"]
        little_endian_src = comp == b"sowt"

        out_bps = 16 if in_bps == 8 else in_bps
        out_ba = nch * (out_bps // 8)
        out_data_sz = frames * out_ba
        if out_data_sz > 0xFFFFFF00:
            return False

        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(prefix=".porgan_conv_", suffix=".wav", dir=os.path.dirname(os.path.abspath(dst_path)))
        os.close(tmp_fd)
        try:
            with open(tmp_path, "wb") as fout:
                _write_wav_header(fout, info["afmt"], nch, sr, out_bps, out_data_sz)
                fin.seek(info["data_off"])
                rem = in_data_sz
                chunk_frames = max(1, (262144 // in_ba))
                chunk_bytes = chunk_frames * in_ba
                while rem > 0:
                    raw = fin.read(min(rem, chunk_bytes))
                    if not raw:
                        break
                    usable = len(raw) - (len(raw) % in_ba)
                    if usable <= 0:
                        break
                    raw = raw[:usable]
                    rem -= usable

                    if in_bps == 8:
                        # AIFF 8-bit is signed; promote to 16-bit signed LE PCM
                        arr_in = array.array("b")
                        arr_in.frombytes(raw)
                        arr_out = array.array("h", (v << 8 for v in arr_in))
                        fout.write(arr_out.tobytes())
                    elif little_endian_src:
                        fout.write(raw)
                    elif in_bps == 16:
                        arr = array.array("h")
                        arr.frombytes(raw)
                        arr.byteswap()
                        fout.write(arr.tobytes())
                    elif in_bps == 24:
                        out = bytearray(len(raw))
                        out[0::3] = raw[2::3]
                        out[1::3] = raw[1::3]
                        out[2::3] = raw[0::3]
                        fout.write(out)
                    elif in_bps == 32 and info["afmt"] == 1:
                        arr = array.array("i")
                        arr.frombytes(raw)
                        arr.byteswap()
                        fout.write(arr.tobytes())
                    elif in_bps == 32 and info["afmt"] == 3:
                        arr = array.array("f")
                        arr.frombytes(raw)
                        arr.byteswap()
                        fout.write(arr.tobytes())
                    elif in_bps == 64 and info["afmt"] == 3:
                        arr = array.array("d")
                        arr.frombytes(raw)
                        arr.byteswap()
                        fout.write(arr.tobytes())
                    else:
                        return False
            os.replace(tmp_path, dst_path)
            return True
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg executable on PATH or common Windows install paths."""
    found = shutil.which("ffmpeg")
    if found and os.path.isfile(found):
        return found
    localappdata = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    candidates = [
        os.path.join(localappdata, "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def _convert_via_ffmpeg(src_path: str, dst_path: str) -> bool:
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        return False
    dst_abs = os.path.abspath(dst_path)
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=".porgan_ff_", suffix=".wav", dir=dst_dir)
    os.close(tmp_fd)
    try:
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-v", "error", "-i", src_path, "-vn", "-c:a", "pcm_s24le", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
        if proc.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 44:
            return False
        os.replace(tmp_path, dst_abs)
        return True
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def convert_audio_to_wav(src_path: str, dst_path: str) -> str:
    """Convert any supported audio file to uncompressed PCM/Float WAV and verify header."""
    src_abs = os.path.abspath(src_path)
    dst_abs = os.path.abspath(dst_path)
    if not os.path.isfile(src_abs):
        raise FileNotFoundError(f"Audio file not found: {src_abs}")

    _, ext = os.path.splitext(src_abs)
    ext_low = ext.lower()

    ok = False
    if ext_low in AIFF_EXTS:
        ok = _convert_aiff_to_wav_pure(src_abs, dst_abs)
    if not ok:
        ok = _convert_via_ffmpeg(src_abs, dst_abs)

    if not ok:
        if ext_low in AIFF_EXTS:
            raise RuntimeError(f"Unsupported AIFF/AIFC codec in '{os.path.basename(src_abs)}' and ffmpeg was not found.")
        raise RuntimeError(
            f"Cannot convert '{os.path.basename(src_abs)}' ({ext_low}) to WAV: ffmpeg is required for compressed formats."
        )

    with open(dst_abs, "rb") as f:
        if _parse_wav_header_raw(f) is None:
            raise RuntimeError(f"Converted WAV verification failed for '{os.path.basename(dst_abs)}'.")
    return dst_abs


def ensure_readable_wav(path: str) -> Optional[str]:
    """Return path directly if it is a readable WAV, otherwise convert to temp cache and return cached WAV path."""
    if not path or not os.path.isfile(path):
        return None
    ap = os.path.abspath(path)
    _, ext = os.path.splitext(ap)
    if ext.lower() == ".wav":
        try:
            with open(ap, "rb") as f:
                if _parse_wav_header_raw(f) is not None:
                    return ap
        except OSError:
            return None
    elif ext.lower() not in SUPPORTED_AUDIO_EXTS:
        return None

    try:
        st = os.stat(ap)
        key_src = f"{os.path.normcase(ap)}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return None

    cache_dir = os.path.join(tempfile.gettempdir(), "porgan_audio_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_wav = os.path.join(cache_dir, f"{hashlib.sha1(key_src.encode('utf-8')).hexdigest()[:16]}.wav")
    if os.path.isfile(cache_wav):
        try:
            with open(cache_wav, "rb") as f:
                if _parse_wav_header_raw(f) is not None:
                    return cache_wav
        except OSError:
            pass

    try:
        return convert_audio_to_wav(ap, cache_wav)
    except Exception:
        return None


def read_audio_metadata(path: str) -> Optional[dict]:
    """Read metadata for WAV (direct), AIFF/AIFC (header-only), or compressed audio (cached conversion)."""
    if not path or not os.path.isfile(path):
        return None
    ap = os.path.abspath(path)
    _, ext = os.path.splitext(ap)
    ext_low = ext.lower()

    if ext_low == ".wav":
        try:
            with open(ap, "rb") as f:
                parsed = _parse_wav_header_raw(f)
                if parsed is not None:
                    afmt, nch, sr, ba, bps, _doff, data_sz = parsed
                    total_frames = data_sz // ba
                    if total_frames > 0:
                        return {
                            "afmt": afmt,
                            "channels": nch,
                            "sr": sr,
                            "block_align": ba,
                            "bps": bps,
                            "total_frames": total_frames,
                            "duration": total_frames / float(sr),
                        }
        except OSError:
            return None

    if ext_low in AIFF_EXTS:
        try:
            with open(ap, "rb") as f:
                info = parse_aiff_header(f)
                if info is not None:
                    return {
                        "afmt": info["afmt"],
                        "channels": info["channels"],
                        "sr": info["sr"],
                        "block_align": info["block_align"],
                        "bps": info["bps"],
                        "total_frames": info["total_frames"],
                        "duration": info["duration"],
                    }
        except OSError:
            pass

    resolved = ensure_readable_wav(ap)
    if not resolved:
        return None
    try:
        with open(resolved, "rb") as f:
            parsed = _parse_wav_header_raw(f)
            if parsed is None:
                return None
            afmt, nch, sr, ba, bps, _doff, data_sz = parsed
            total_frames = data_sz // ba
            if total_frames <= 0:
                return None
            return {
                "afmt": afmt,
                "channels": nch,
                "sr": sr,
                "block_align": ba,
                "bps": bps,
                "total_frames": total_frames,
                "duration": total_frames / float(sr),
            }
    except OSError:
        return None

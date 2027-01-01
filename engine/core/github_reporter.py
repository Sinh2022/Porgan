"""
Direct GitHub Issue, Feature Request, Log Reporting & Release Update Checker
for Porgan (`Sinh2022/Porgan`). Pure Python standard library.
"""

from datetime import datetime, timezone
import json
import os
import platform
import re
import shutil
import subprocess
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

GITHUB_REPO = "Sinh2022/Porgan"
APP_VERSION = "2.3.0"


def sanitize_for_github(text: str) -> str:
    """Redact local usernames, GitHub tokens, and proxy credentials before uploading."""
    if not text:
        return ""
    out = re.sub(r"([A-Za-z]:\\Users\\)([^\\/\s]+)", r"\1<USER>", text)
    out = re.sub(r"(/Users/|/home/)([^/\s]+)", r"\1<USER>", out)
    out = re.sub(r"\b(ghp_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]{10,})\b", "<REDACTED_TOKEN>", out)
    out = re.sub(r"(https?|socks[45])://[^:@\s/]+:[^@\s/]+@", r"\1://<REDACTED>@", out)
    return out


def _build_urllib_opener(proxy: Optional[dict] = None) -> urllib.request.OpenerDirector:
    if not proxy:
        return urllib.request.build_opener()
    mode = str(proxy.get("proxyMode") or "system").lower()
    if mode == "none":
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if mode == "custom":
        cp = proxy.get("customProxy") or {}
        host = str(cp.get("host") or "").strip()
        port = int(cp.get("port") or 8080)
        if host:
            proto = str(cp.get("protocol") or "http").lower()
            scheme = "http" if proto not in ("http", "https") else proto
            auth_part = ""
            if cp.get("auth") and cp.get("username"):
                user = urllib.parse.quote(str(cp.get("username")), safe="")
                pwd = urllib.parse.quote(str(cp.get("password") or ""), safe="")
                auth_part = f"{user}:{pwd}@"
            proxy_url = f"{scheme}://{auth_part}{host}:{port}"
            return urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            )
    return urllib.request.build_opener()


def _resolve_token(token: Optional[str] = None) -> Optional[str]:
    for cand in (token, os.environ.get("PORGAN_GITHUB_TOKEN"), os.environ.get("GITHUB_TOKEN")):
        if cand and str(cand).strip():
            return str(cand).strip()
    return None


def _gh_cli_authenticated() -> bool:
    gh = shutil.which("gh")
    if not gh:
        return False
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 4,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run([gh, "auth", "status"], **kwargs)
        return proc.returncode == 0
    except Exception:
        return False


def get_github_auth_status(token: Optional[str] = None) -> dict[str, Any]:
    if _resolve_token(token):
        return {"mode": "token", "direct_enabled": True, "repo": GITHUB_REPO}
    if _gh_cli_authenticated():
        return {"mode": "gh_cli", "direct_enabled": True, "repo": GITHUB_REPO}
    return {"mode": "browser", "direct_enabled": False, "repo": GITHUB_REPO}


def format_issue_payload(
    kind: str,
    title: str,
    description: str,
    logs: Optional[list[str]] = None,
    app_version: str = APP_VERSION,
    system_info: Optional[dict[str, Any]] = None,
) -> tuple[str, str, list[str]]:
    clean_title = sanitize_for_github((title or "").strip()) or "User Report"
    clean_desc = sanitize_for_github((description or "").strip()) or "_No additional description provided._"

    k = (kind or "bug").lower()
    if k == "feature":
        prefix = "[Feature Request]: "
        labels = ["enhancement"]
        section_heading = "### Feature Request"
    elif k == "log":
        prefix = "[Log Report]: "
        labels = ["bug"]
        section_heading = "### Diagnostic Log Report"
    else:
        prefix = "[Bug]: "
        labels = ["bug"]
        section_heading = "### Bug Description"

    full_title = clean_title if clean_title.startswith(("[Bug]:", "[Feature Request]:", "[Log Report]:")) else f"{prefix}{clean_title}"

    info = system_info or {}
    os_str = sanitize_for_github(str(info.get("os") or f"{platform.system()} {platform.release()}"))
    view_str = sanitize_for_github(str(info.get("view") or "Desktop"))
    daw_str = sanitize_for_github(str(info.get("daw") or "N/A"))
    ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    parts = [
        section_heading,
        clean_desc,
        "",
        "### Environment",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **App Version** | `v{app_version}` |",
        f"| **OS** | `{os_str}` |",
        f"| **Workspace** | `{view_str}` |",
        f"| **DAW / Context** | `{daw_str}` |",
        f"| **Timestamp** | `{ts_str}` |",
    ]

    if logs:
        sanitized_logs = [sanitize_for_github(str(line)) for line in logs[-80:] if str(line).strip()]
        if sanitized_logs:
            joined = "\n".join(sanitized_logs)
            parts.extend([
                "",
                "<details>",
                f"<summary>Activity Logs ({len(sanitized_logs)} entries)</summary>",
                "",
                "```text",
                joined,
                "```",
                "</details>",
            ])

    return full_title, "\n".join(parts), labels


def build_github_issue_url(title: str, body: str, labels: Optional[list[str]] = None) -> str:
    base = f"https://github.com/{GITHUB_REPO}/issues/new"
    lbl_str = ",".join(labels or [])

    def _encode(b_text: str) -> str:
        params: dict[str, str] = {"title": title, "body": b_text}
        if lbl_str:
            params["labels"] = lbl_str
        return f"{base}?{urllib.parse.urlencode(params)}"

    url = _encode(body)
    if len(url) <= 6500:
        return url

    # Trim body cleanly so URL stays within browser/Windows shell limits
    lo, hi = 0, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = body[:mid] + "\n\n...(truncated for URL length)"
        if len(_encode(cand)) <= 6500:
            lo = mid
        else:
            hi = mid - 1
    return _encode(body[:lo] + "\n\n...(truncated for URL length)")


def submit_github_issue(
    kind: str,
    title: str,
    description: str,
    logs: Optional[list[str]] = None,
    app_version: str = APP_VERSION,
    system_info: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
    proxy: Optional[dict] = None,
    prefer_browser: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    full_title, body, labels = format_issue_payload(
        kind=kind,
        title=title,
        description=description,
        logs=logs,
        app_version=app_version,
        system_info=system_info,
    )
    issue_url = build_github_issue_url(full_title, body, labels)

    if prefer_browser or dry_run:
        return {
            "submitted": False,
            "mode": "browser_url",
            "issue_url": issue_url,
            "title": full_title,
            "body": body,
            "labels": labels,
        }

    resolved_token = _resolve_token(token)
    if resolved_token:
        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/issues"
        payload = json.dumps({"title": full_title, "body": body, "labels": labels}).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {resolved_token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": f"Porgan/{app_version}",
            },
        )
        opener = _build_urllib_opener(proxy)
        try:
            with opener.open(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {
                    "submitted": True,
                    "mode": "api",
                    "issue_number": data.get("number"),
                    "issue_url": data.get("html_url") or issue_url,
                    "title": full_title,
                }
        except urllib.error.HTTPError as exc:
            err_msg = exc.read().decode("utf-8", errors="replace")[:300]
            return {
                "submitted": False,
                "mode": "browser_url",
                "issue_url": issue_url,
                "error": f"GitHub API HTTP {exc.code}: {err_msg}",
                "title": full_title,
            }
        except Exception as exc:
            return {
                "submitted": False,
                "mode": "browser_url",
                "issue_url": issue_url,
                "error": str(exc),
                "title": full_title,
            }

    if _gh_cli_authenticated():
        gh = shutil.which("gh") or "gh"
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 15}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        cmd = [gh, "issue", "create", "--repo", GITHUB_REPO, "--title", full_title, "--body", body]
        for lbl in labels:
            cmd.extend(["--label", lbl])
        try:
            proc = subprocess.run(cmd, **kwargs)
            if proc.returncode != 0 and labels:
                cmd_no_lbl = [gh, "issue", "create", "--repo", GITHUB_REPO, "--title", full_title, "--body", body]
                proc = subprocess.run(cmd_no_lbl, **kwargs)
            if proc.returncode == 0:
                out_url = (proc.stdout or "").strip().splitlines()[-1].strip()
                m = re.search(r"/issues/(\d+)", out_url)
                return {
                    "submitted": True,
                    "mode": "gh_cli",
                    "issue_number": int(m.group(1)) if m else None,
                    "issue_url": out_url or issue_url,
                    "title": full_title,
                }
        except Exception:
            pass

    return {
        "submitted": False,
        "mode": "browser_url",
        "issue_url": issue_url,
        "title": full_title,
        "body": body,
        "labels": labels,
    }


def _parse_semver(tag: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", tag or "")]
    return tuple(nums) if nums else (0,)


def check_github_updates(
    current_version: str = APP_VERSION,
    beta_channel: bool = False,
    proxy: Optional[dict] = None,
) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/releases?per_page=10"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Porgan/{current_version}",
        },
    )
    opener = _build_urllib_opener(proxy)
    with opener.open(req, timeout=10) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    eligible = [
        r for r in (releases or [])
        if not r.get("draft") and (beta_channel or not r.get("prerelease"))
    ]
    if not eligible:
        return {
            "current_version": current_version,
            "latest_version": current_version,
            "has_update": False,
            "release_url": f"https://github.com/{GITHUB_REPO}/releases",
            "asset_url": None,
            "release_name": f"Porgan v{current_version}",
        }

    latest = eligible[0]
    latest_tag = str(latest.get("tag_name") or current_version)
    latest_ver = latest_tag.lstrip("vV")
    has_update = _parse_semver(latest_ver) > _parse_semver(current_version)
    assets = latest.get("assets") or []
    exe_asset = next(
        (a.get("browser_download_url") for a in assets if str(a.get("name", "")).lower().endswith(".exe")),
        None,
    )
    return {
        "current_version": current_version,
        "latest_version": latest_ver,
        "has_update": has_update,
        "release_url": latest.get("html_url") or f"https://github.com/{GITHUB_REPO}/releases",
        "asset_url": exe_asset,
        "release_name": latest.get("name") or f"Porgan {latest_tag}",
    }

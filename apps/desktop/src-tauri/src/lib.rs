#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::window::{Effect, EffectsBuilder};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, Theme, WindowEvent};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

struct AppRuntimeState {
    minimize_to_tray: AtomicBool,
    remember_bounds: AtomicBool,
    force_quit: AtomicBool,
}

impl Default for AppRuntimeState {
    fn default() -> Self {
        Self {
            minimize_to_tray: AtomicBool::new(true),
            remember_bounds: AtomicBool::new(true),
            force_quit: AtomicBool::new(false),
        }
    }
}

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn resolve_engine_path() -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .map_err(|e| format!("Không xác định được thư mục ứng dụng: {e}"))?
        .parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| "Không tìm thấy thư mục cha của file chạy.".to_string())?;

    let candidates = [
        exe_dir.join("porgan-engine.exe"),
        exe_dir.join("porgan-engine-x86_64-pc-windows-msvc.exe"),
        exe_dir.join("binaries").join("porgan-engine-x86_64-pc-windows-msvc.exe"),
        PathBuf::from("src-tauri/binaries/porgan-engine-x86_64-pc-windows-msvc.exe"),
        PathBuf::from("binaries/porgan-engine-x86_64-pc-windows-msvc.exe"),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "Không tìm thấy porgan-engine.exe. Đã tìm tại: {}",
        candidates[0].display()
    ))
}

async fn run_engine_command(
    app: AppHandle,
    subcommand: &str,
    payload: Option<Value>,
) -> Result<Value, String> {
    let engine_path = resolve_engine_path()?;
    let mut temp_req_path: Option<PathBuf> = None;

    let mut cmd = Command::new(&engine_path);
    cmd.arg(subcommand);

    if let Some(json_val) = payload {
        let req_file = std::env::temp_dir().join(format!("porgan_req_{}.json", Uuid::new_v4()));
        let serialized = serde_json::to_string(&json_val)
            .map_err(|e| format!("Lỗi serialize JSON: {e}"))?;
        tokio::fs::write(&req_file, serialized.as_bytes())
            .await
            .map_err(|e| format!("Lỗi ghi file tạm request: {e}"))?;
        cmd.arg("--request").arg(&req_file);
        temp_req_path = Some(req_file);
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Không thể khởi chạy engine ({}): {e}", engine_path.display()))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Không đọc được stdout từ engine.".to_string())?;
    let stderr_task = child.stderr.take().map(|stderr| {
        tokio::spawn(async move {
            let mut err_reader = BufReader::new(stderr).lines();
            let mut lines: Vec<String> = Vec::new();
            let mut total_bytes: usize = 0;
            while let Ok(Some(line)) = err_reader.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                total_bytes += trimmed.len() + 1;
                lines.push(trimmed.to_string());
                while lines.len() > 24 || (total_bytes > 8192 && lines.len() > 1) {
                    let removed = lines.remove(0);
                    total_bytes = total_bytes.saturating_sub(removed.len() + 1);
                }
            }
            lines.join("\n")
        })
    });
    let mut reader = BufReader::new(stdout).lines();

    let mut final_result: Option<Value> = None;
    while let Ok(Some(line)) = reader.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if msg_type == "progress" {
                let _ = app.emit("engine-progress", &val);
            } else if msg_type == "result" {
                final_result = Some(val);
            }
        }
    }

    let status = child
        .wait()
        .await
        .map_err(|e| format!("Lỗi chờ tiến trình engine: {e}"))?;
    let stderr_tail = match stderr_task {
        Some(handle) => handle.await.unwrap_or_default(),
        None => String::new(),
    };

    if let Some(p) = temp_req_path {
        let _ = tokio::fs::remove_file(p).await;
    }

    match final_result {
        Some(val) => {
            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            if ok {
                Ok(val.get("data").cloned().unwrap_or(Value::Null))
            } else {
                let err_msg = val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Lỗi không xác định từ engine.");
                Err(err_msg.to_string())
            }
        }
        None => {
            let code = status.code().unwrap_or(-1);
            if stderr_tail.is_empty() {
                Err(format!(
                    "Engine kết thúc với mã {code} nhưng không trả về kết quả."
                ))
            } else {
                Err(format!(
                    "Engine kết thúc với mã {code} nhưng không trả về kết quả.\n{stderr_tail}"
                ))
            }
        }
    }
}

#[tauri::command]
async fn get_default_paths(app: AppHandle) -> Result<Value, String> {
    run_engine_command(app, "default-paths", None).await
}

#[tauri::command]
fn get_initial_arg() -> Option<String> {
    let arg = std::env::args().nth(1)?;
    let p = PathBuf::from(&arg);
    if p.exists() {
        Some(arg)
    } else {
        None
    }
}

#[tauri::command]
async fn inspect_project(
    app: AppHandle,
    path: String,
    group_vocals: bool,
    custom_buses: Option<Value>,
) -> Result<Value, String> {
    run_engine_command(
        app,
        "inspect-project",
        Some(serde_json::json!({
            "path": path,
            "group_vocals": group_vocals,
            "custom_buses": custom_buses,
        })),
    )
    .await
}

#[tauri::command]
async fn inspect_multitrack(
    app: AppHandle,
    inputs: Vec<String>,
    group_vocals: bool,
    custom_buses: Option<Value>,
) -> Result<Value, String> {
    run_engine_command(
        app,
        "inspect-multitrack",
        Some(serde_json::json!({
            "inputs": inputs,
            "group_vocals": group_vocals,
            "custom_buses": custom_buses,
        })),
    )
    .await
}

#[tauri::command]
async fn detect_bpm(app: AppHandle, wav_paths: Vec<String>) -> Result<Value, String> {
    run_engine_command(
        app,
        "detect-bpm",
        Some(serde_json::json!({ "wav_paths": wav_paths })),
    )
    .await
}

#[tauri::command]
async fn analyze_audio(
    app: AppHandle,
    wav_paths: Vec<String>,
    include_structure: Option<bool>,
    track_meta: Option<Value>,
    bpm_override: Option<f64>,
    ml_mode: Option<String>,
    allow_research_models: Option<bool>,
) -> Result<Value, String> {
    run_engine_command(
        app,
        "analyze-audio",
        Some(serde_json::json!({
            "wav_paths": wav_paths,
            "include_structure": include_structure.unwrap_or(false),
            "track_meta": track_meta,
            "bpm_override": bpm_override,
            "ml_mode": ml_mode.unwrap_or_else(|| "off".to_string()),
            "allow_research_models": allow_research_models.unwrap_or(false),
        })),
    )
    .await
}

#[tauri::command]
async fn detect_structure(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "detect-structure", Some(payload)).await
}

#[tauri::command]
async fn resolve_section_edits(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "resolve-section-edits", Some(payload)).await
}

#[tauri::command]
async fn analyze_gainstage(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "analyze-gainstage", Some(payload)).await
}

#[tauri::command]
async fn run_gainstage(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "run-gainstage", Some(payload)).await
}

#[tauri::command]
async fn run_organize(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "organize", Some(payload)).await
}

#[tauri::command]
async fn run_create_multitrack(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "create-multitrack", Some(payload)).await
}

#[tauri::command]
async fn list_daw_templates(app: AppHandle, payload: Option<Value>) -> Result<Value, String> {
    run_engine_command(app, "list-templates", payload).await
}

#[tauri::command]
async fn vault_status(app: AppHandle, payload: Option<Value>) -> Result<Value, String> {
    run_engine_command(app, "vault-status", payload).await
}

#[tauri::command]
async fn vault_request_otp(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "vault-request-otp", Some(payload)).await
}

#[tauri::command]
async fn vault_verify_otp(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "vault-verify-otp", Some(payload)).await
}

#[tauri::command]
async fn vault_deactivate(app: AppHandle) -> Result<Value, String> {
    run_engine_command(app, "vault-deactivate", None).await
}

#[tauri::command]
async fn vault_export_backup(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "vault-export-backup", Some(payload)).await
}

#[tauri::command]
async fn vault_import_backup(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "vault-import-backup", Some(payload)).await
}

#[tauri::command]
async fn vault_add_email(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "vault-add-email", Some(payload)).await
}

#[tauri::command]
async fn get_github_status(app: AppHandle, token: Option<String>) -> Result<Value, String> {
    let payload = json!({ "token": token });
    run_engine_command(app, "github-status", Some(payload)).await
}

#[tauri::command]
async fn submit_github_issue(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "submit-github-issue", Some(payload)).await
}

#[tauri::command]
async fn check_updates(app: AppHandle, payload: Value) -> Result<Value, String> {
    run_engine_command(app, "check-updates", Some(payload)).await
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("https://") && !trimmed.starts_with("http://") {
        return Err("Invalid URL scheme.".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", trimmed])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to open URL: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn set_window_theme(app: AppHandle, theme: String) -> Result<(), String> {
    if let Some(window) = app.get_webview_window("main") {
        let target = match theme.as_str() {
            "light" => Some(Theme::Light),
            "dark" => Some(Theme::Dark),
            _ => None,
        };
        let _ = window.set_theme(target);
        #[cfg(target_os = "windows")]
        {
            let effects = EffectsBuilder::new().effect(Effect::Mica).build();
            let _ = window.set_effects(effects);
        }
    }
    Ok(())
}

#[tauri::command]
fn set_startup_enabled(enabled: bool) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let key = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
        if enabled {
            let exe = std::env::current_exe().map_err(|e| format!("Cannot resolve exe: {e}"))?;
            let val = format!("\"{}\"", exe.display());
            let out = std::process::Command::new("reg.exe")
                .args(["add", key, "/v", "Porgan", "/t", "REG_SZ", "/d", &val, "/f"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .map_err(|e| format!("reg add failed: {e}"))?;
            if !out.status.success() {
                return Err(String::from_utf8_lossy(&out.stderr).to_string());
            }
        } else {
            let _ = std::process::Command::new("reg.exe")
                .args(["delete", key, "/v", "Porgan", "/f"])
                .creation_flags(CREATE_NO_WINDOW)
                .output();
        }
    }
    Ok(())
}

#[tauri::command]
fn set_runtime_prefs(
    state: tauri::State<'_, AppRuntimeState>,
    minimize_to_tray: bool,
    remember_bounds: bool,
) -> Result<(), String> {
    state.minimize_to_tray.store(minimize_to_tray, Ordering::Relaxed);
    state.remember_bounds.store(remember_bounds, Ordering::Relaxed);
    Ok(())
}

fn logs_dir_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Cannot resolve AppData dir: {e}"))?;
    Ok(dir.join("logs"))
}

#[tauri::command]
fn append_log_file(app: AppHandle, line: String) -> Result<(), String> {
    let dir = logs_dir_path(&app)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create log dir: {e}"))?;
    let log_file = dir.join("porgan.log");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file)
        .map_err(|e| format!("Cannot open log file: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("Cannot write log: {e}"))?;
    Ok(())
}

#[tauri::command]
fn open_log_folder(app: AppHandle) -> Result<(), String> {
    let dir = logs_dir_path(&app)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create log dir: {e}"))?;
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer.exe")
            .arg(&dir)
            .spawn()
            .map_err(|e| format!("Cannot open Explorer: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn clear_app_cache(app: AppHandle) -> Result<Value, String> {
    let mut deleted: u64 = 0;
    let mut freed: u64 = 0;
    let tmp = std::env::temp_dir();
    if let Ok(entries) = std::fs::read_dir(&tmp) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.starts_with("porgan_") && name.ends_with(".json") {
                    if let Ok(meta) = p.metadata() {
                        freed += meta.len();
                    }
                    if std::fs::remove_file(&p).is_ok() {
                        deleted += 1;
                    }
                }
            }
        }
    }
    if let Ok(log_dir) = logs_dir_path(&app) {
        if let Ok(entries) = std::fs::read_dir(&log_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    if let Ok(meta) = p.metadata() {
                        freed += meta.len();
                    }
                    if std::fs::remove_file(&p).is_ok() {
                        deleted += 1;
                    }
                }
            }
        }
    }
    Ok(json!({ "deleted_files": deleted, "freed_bytes": freed }))
}

#[tauri::command]
async fn export_settings_file(path: String, settings: Value) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(&settings)
        .map_err(|e| format!("Serialize error: {e}"))?;
    tokio::fs::write(&path, txt.as_bytes())
        .await
        .map_err(|e| format!("Write error: {e}"))?;
    Ok(())
}

#[tauri::command]
async fn import_settings_file(path: String) -> Result<Value, String> {
    let raw = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Read error: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    Ok(val)
}

fn settings_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Không lấy được AppData dir: {e}"))?;
    Ok(dir.join("settings.json"))
}

fn previous_settings_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Không lấy được AppData dir: {e}"))?;
    Ok(dir.join("settings.json.prev"))
}

fn atomic_write_json(path: &PathBuf, value: &Value, save_prev: bool) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Lỗi tạo thư mục settings: {e}"))?;
    }
    let txt = serde_json::to_string_pretty(value)
        .map_err(|e| format!("Lỗi serialize settings: {e}"))?;

    if save_prev && path.is_file() {
        if let Ok(existing_raw) = std::fs::read_to_string(path) {
            if serde_json::from_str::<Value>(&existing_raw).is_ok() {
                let prev_path = path.with_file_name("settings.json.prev");
                let _ = std::fs::write(&prev_path, existing_raw.as_bytes());
            }
        }
    }

    let tmp_path = path.with_file_name(format!("settings_{}.json.tmp", Uuid::new_v4()));
    {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("Lỗi tạo file tạm settings: {e}"))?;
        f.write_all(txt.as_bytes())
            .map_err(|e| format!("Lỗi ghi file tạm settings: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("Lỗi flush settings: {e}"))?;
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp_path, path)
                .map_err(|e2| format!("Lỗi thay thế settings.json: {e2} ({err})"))?;
        } else {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("Lỗi lưu settings.json: {err}"));
        }
    }
    Ok(())
}

#[tauri::command]
async fn load_settings(app: AppHandle) -> Result<Value, String> {
    let path = settings_file_path(&app)?;
    if !path.is_file() {
        return Ok(Value::Null);
    }
    let raw = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Lỗi đọc settings: {e}"))?;
    let val: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    Ok(val)
}

#[tauri::command]
async fn save_settings(app: AppHandle, settings: Value) -> Result<(), String> {
    let path = settings_file_path(&app)?;
    tokio::task::spawn_blocking(move || atomic_write_json(&path, &settings, true))
        .await
        .map_err(|e| format!("Lỗi tác vụ lưu settings: {e}"))?
}

#[tauri::command]
async fn has_previous_settings(app: AppHandle) -> Result<bool, String> {
    let prev = previous_settings_file_path(&app)?;
    if !prev.is_file() {
        return Ok(false);
    }
    match tokio::fs::read_to_string(&prev).await {
        Ok(raw) => Ok(serde_json::from_str::<Value>(&raw)
            .map(|v| v.is_object())
            .unwrap_or(false)),
        Err(_) => Ok(false),
    }
}

#[tauri::command]
async fn restore_previous_settings(app: AppHandle) -> Result<Value, String> {
    let prev = previous_settings_file_path(&app)?;
    if !prev.is_file() {
        return Err("No previous settings backup found.".to_string());
    }
    let raw = tokio::fs::read_to_string(&prev)
        .await
        .map_err(|e| format!("Cannot read previous settings: {e}"))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Previous settings backup is corrupted JSON: {e}"))?;
    if !val.is_object() {
        return Err("Previous settings backup is not a JSON object.".to_string());
    }
    let path = settings_file_path(&app)?;
    let val_clone = val.clone();
    tokio::task::spawn_blocking(move || atomic_write_json(&path, &val_clone, false))
        .await
        .map_err(|e| format!("Restore task error: {e}"))??;
    Ok(val)
}

#[tauri::command]
fn check_dir_writable(path: String) -> Result<Value, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Ok(json!({
            "exists": false,
            "writable": false,
            "resolved": "",
            "warning": "No folder path configured."
        }));
    }
    let target = PathBuf::from(trimmed);
    let exists = target.is_dir();
    let mut probe_dir = if exists {
        target.clone()
    } else {
        let mut anc = target.as_path();
        while let Some(p) = anc.parent() {
            if p.is_dir() {
                anc = p;
                break;
            }
            anc = p;
        }
        anc.to_path_buf()
    };
    if !probe_dir.is_dir() {
        return Ok(json!({
            "exists": false,
            "writable": false,
            "resolved": target.display().to_string(),
            "warning": "Drive or parent folder is unavailable or offline."
        }));
    }
    let probe = probe_dir.join(format!(".porgan_probe_{}", Uuid::new_v4()));
    let writable = match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    };
    if !writable {
        probe_dir = target.clone();
    }
    Ok(json!({
        "exists": exists,
        "writable": writable,
        "resolved": target.display().to_string(),
        "warning": if !writable {
            Some(format!("Folder is not writable: {}", probe_dir.display()))
        } else {
            None::<String>
        }
    }))
}

#[tauri::command]
fn get_app_diagnostics(app: AppHandle) -> Result<Value, String> {
    let settings_path = settings_file_path(&app).ok().map(|p| p.display().to_string()).unwrap_or_default();
    let prev_exists = previous_settings_file_path(&app).map(|p| p.is_file()).unwrap_or(false);
    let logs_dir = logs_dir_path(&app).ok().map(|p| p.display().to_string()).unwrap_or_default();
    let engine_res = resolve_engine_path();
    Ok(json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "os": format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        "settings_path": settings_path,
        "logs_dir": logs_dir,
        "engine_available": engine_res.is_ok(),
        "engine_path": engine_res.ok().map(|p| p.display().to_string()),
        "has_previous_settings": prev_exists
    }))
}

#[tauri::command]
async fn export_diagnostics_bundle(path: String, bundle: Value) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(&bundle)
        .map_err(|e| format!("Serialize error: {e}"))?;
    tokio::fs::write(&path, txt.as_bytes())
        .await
        .map_err(|e| format!("Write error: {e}"))?;
    Ok(())
}

#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.exists() {
        return Err(format!("Đường dẫn không tồn tại: {path}"));
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = std::process::Command::new("explorer.exe");
        if p.is_file() {
            cmd.arg("/select,").arg(&p);
        } else {
            cmd.arg(&p);
        }
        cmd.spawn()
            .map_err(|e| format!("Không thể mở Explorer: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn open_path_default(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.exists() {
        return Err(format!("File không tồn tại: {path}"));
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &path])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Không thể mở file: {e}"))?;
    }
    Ok(())
}

fn persist_window_bounds(app: &AppHandle) {
    let Ok(settings_path) = settings_file_path(app) else { return };
    let Some(win) = app.get_webview_window("main") else { return };
    let Ok(pos) = win.outer_position() else { return };
    let Ok(sz) = win.outer_size() else { return };
    if sz.width < 800 || sz.height < 550 {
        return;
    }
    let mut val = if let Ok(raw) = std::fs::read_to_string(&settings_path) {
        serde_json::from_str::<Value>(&raw).unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "windowBounds".to_string(),
            json!({ "x": pos.x, "y": pos.y, "width": sz.width, "height": sz.height }),
        );
        if let Some(parent) = settings_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = atomic_write_json(&settings_path, &val, false);
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppRuntimeState::default())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let mut init_theme = Some(Theme::Dark);
            let mut init_tray = true;
            let mut init_bounds = true;
            let mut saved_bounds: Option<(i32, i32, u32, u32)> = None;

            if let Ok(sp) = settings_file_path(app.handle()) {
                if let Ok(raw) = std::fs::read_to_string(&sp) {
                    if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                        if let Some(sys) = val.get("system") {
                            if let Some(gen) = sys.get("general") {
                                if let Some(b) = gen.get("minimizeToTray").and_then(|v| v.as_bool()) {
                                    init_tray = b;
                                }
                                if let Some(b) = gen.get("rememberWindowBounds").and_then(|v| v.as_bool()) {
                                    init_bounds = b;
                                }
                                if let Some(th) = gen.get("theme").and_then(|v| v.as_str()) {
                                    init_theme = match th {
                                        "light" => Some(Theme::Light),
                                        "dark" => Some(Theme::Dark),
                                        _ => None,
                                    };
                                }
                            }
                        }
                        if init_bounds {
                            if let Some(wb) = val.get("windowBounds") {
                                if let (Some(x), Some(y), Some(w), Some(h)) = (
                                    wb.get("x").and_then(|v| v.as_i64()),
                                    wb.get("y").and_then(|v| v.as_i64()),
                                    wb.get("width").and_then(|v| v.as_u64()),
                                    wb.get("height").and_then(|v| v.as_u64()),
                                ) {
                                    if w >= 900 && h >= 600 && x > -3000 && y > -3000 {
                                        saved_bounds = Some((x as i32, y as i32, w as u32, h as u32));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some(st) = app.try_state::<AppRuntimeState>() {
                st.minimize_to_tray.store(init_tray, Ordering::Relaxed);
                st.remember_bounds.store(init_bounds, Ordering::Relaxed);
            }

            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_theme(init_theme);
                #[cfg(target_os = "windows")]
                {
                    let effects = EffectsBuilder::new().effect(Effect::Mica).build();
                    let _ = window.set_effects(effects);
                }
                if let Some((x, y, w, h)) = saved_bounds {
                    let _ = window.set_size(PhysicalSize::new(w, h));
                    let _ = window.set_position(PhysicalPosition::new(x, y));
                }
                let app_handle = app.handle().clone();
                window.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { api, .. } = event {
                        let st = app_handle.state::<AppRuntimeState>();
                        if st.remember_bounds.load(Ordering::Relaxed) {
                            persist_window_bounds(&app_handle);
                        }
                        if !st.force_quit.load(Ordering::Relaxed)
                            && st.minimize_to_tray.load(Ordering::Relaxed)
                        {
                            api.prevent_close();
                            if let Some(w) = app_handle.get_webview_window("main") {
                                let _ = w.hide();
                            }
                        }
                    }
                });
            }

            if let Ok(show_item) = MenuItem::with_id(app, "show", "Show Porgan", true, None::<&str>) {
                if let Ok(quit_item) = MenuItem::with_id(app, "quit", "Quit Porgan", true, None::<&str>) {
                    if let Ok(menu) = Menu::with_items(app, &[&show_item, &quit_item]) {
                        let mut builder = TrayIconBuilder::new()
                            .menu(&menu)
                            .tooltip("Porgan")
                            .show_menu_on_left_click(false)
                            .on_menu_event(|app, event| match event.id.as_ref() {
                                "show" => {
                                    if let Some(w) = app.get_webview_window("main") {
                                        let _ = w.unminimize();
                                        let _ = w.show();
                                        let _ = w.set_focus();
                                    }
                                }
                                "quit" => {
                                    let st = app.state::<AppRuntimeState>();
                                    st.force_quit.store(true, Ordering::Relaxed);
                                    if st.remember_bounds.load(Ordering::Relaxed) {
                                        persist_window_bounds(app);
                                    }
                                    app.exit(0);
                                }
                                _ => {}
                            })
                            .on_tray_icon_event(|tray, event| {
                                if let TrayIconEvent::Click {
                                    button: MouseButton::Left,
                                    button_state: MouseButtonState::Up,
                                    ..
                                } = event
                                {
                                    let app = tray.app_handle();
                                    if let Some(w) = app.get_webview_window("main") {
                                        let _ = w.unminimize();
                                        let _ = w.show();
                                        let _ = w.set_focus();
                                    }
                                }
                            });
                        if let Some(icon) = app.default_window_icon() {
                            builder = builder.icon(icon.clone());
                        }
                        let _ = builder.build(app);
                    }
                }
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_default_paths,
            get_initial_arg,
            inspect_project,
            inspect_multitrack,
            detect_bpm,
            analyze_audio,
            detect_structure,
            resolve_section_edits,
            analyze_gainstage,
            run_gainstage,
            run_organize,
            run_create_multitrack,
            list_daw_templates,
            vault_status,
            vault_request_otp,
            vault_verify_otp,
            vault_deactivate,
            vault_export_backup,
            vault_import_backup,
            vault_add_email,
            get_github_status,
            submit_github_issue,
            check_updates,
            open_external_url,
            set_window_theme,
            set_startup_enabled,
            set_runtime_prefs,
            append_log_file,
            open_log_folder,
            clear_app_cache,
            export_settings_file,
            import_settings_file,
            load_settings,
            save_settings,
            has_previous_settings,
            restore_previous_settings,
            check_dir_writable,
            get_app_diagnostics,
            export_diagnostics_bundle,
            reveal_in_explorer,
            open_path_default
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

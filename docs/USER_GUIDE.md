# User Guide

## 1. Organize Project (Existing DAW Session)

1. Open **Porgan** (defaults to **Organize Project**).
2. Drag and drop a DAW project file (`.npr`, `.cpr`, `.flp`, `.dawproject`, `.als`, `.rpp`, `.tracktionedit`, `.ardour`, or `.txt`) anywhere onto the window — or click **Browse Project...**.
3. **Review on the Bus Preview Board**:
   - Tracks are automatically grouped into 13 instrument Buses (`DRUM`, `PERCUSSION`, `BASS`, `GUITAR`, `KEY`, `SYNTH`, `STRINGS`, `BRASS`, `WOODWINDS`, `CHOIR`, `WORLD`, `FX`, `VOCAL`), with empty Buses automatically hidden.
   - Use the **search bar** to find a track, drag-and-drop or use the quick-pick menu to move tracks between Buses, click **`+ Add Bus`** to create custom Buses with custom names and colors, or click **`×`** on a track to **exclude it cleanly from export** (excluded tracks are omitted directly rather than moved to a Top-Level group).
   - If the project is still at factory default tempo (`120.0` BPM, or `130.0` BPM for FL Studio) and linked `.wav` files are found, Porgan automatically detects the real BPM and Key (Camelot).
   - Enable **Song Structure Markers** to detect song sections (`INTRO`, `VERSE`, `PRE`, `CHORUS`, `POST`, `BRIDGE`, `FINAL CHORUS`, `OUTRO`) and write native DAW markers.
4. Click **Export Organized Project** at the bottom right.
   - By default, a safe `<Name>_Organized.<ext>` file is created alongside the original.
   - Enable **Overwrite original (.bak)** in **`Settings → Export & Safety`** (`Ctrl+,`) if you prefer in-place replacement (automatically creates and verifies a `.bak` backup first).

> **Tip — Quick Run Mode**: Toggle **Quick Run on drop** in **`Settings → General & Workflow`** if you want dropped files to organize and export immediately without stopping at the Bus Preview Board.

---

## 2. Create New Project (from Multitrack Stems)

1. Switch to **Create New Project** in the left sidebar (or drop a folder of `.wav` / `.aiff` / multi-format audio files directly onto the window).
2. Review the detected tracks and BPM on the **Bus Preview Board** (use **`×`** to exclude reference tracks, stems, or unwanted takes).
3. Optionally select a **DAW Template** discovered in the **DAW Templates** sidebar view so the new project inherits existing routing, Control Room, and VST/FX chains.
4. Configure the output target:
   - **Project Name**: Name used for the generated project files and optional subfolder.
   - **Output Folder**: Defaults to `Documents\Porgan Projects` so raw audio folders stay untouched.
   - **Create Project Subfolder**: Places outputs inside `<OutputDir>\<ProjectName>\`.
   - **Copy WAVs to `Audio/`**: Copies all included stems into `<OutputDir>\<ProjectName>\Audio\` and links every generated DAW project to those copied stems.
   - **Target DAWs**: Select any combination of the 8 DAW formats (`Nuendo`, `Cubase`, `FL Studio`, `DAWproject`, `REAPER`, `Ableton`, `Waveform`, `Ardour`).
5. Click **Create Project & Organize**.

---

## 3. Song Structure, Multitrack Stem Filter & Optional Hybrid ML (`v0.5.0`)

- **Automatic Multitrack Stem Filter (Module 1, default ON)**: When analyzing multitrack sessions with `>= 5` stems, Porgan automatically excludes reference/instrumental prints and FX reverb/delay return tracks (and unnamed full-mix prints matching the summed 100 ms envelope when `>= 6` stems remain) so both A0 DSP and Hybrid ML measure cleaner boundaries. It always retains at least 2 stems and logs an exclusion warning.
- **Optional Hybrid ML (`research_only`, default OFF)**:
  1. Open **`Settings → Audio Analysis & Markers`**.
  2. Enter your authorized **Email** and 6-digit **Authenticator Code**, then click **Submit**.
  3. Complete the **16-character Online OTP** popup to decrypt `v0.5.0/model.onnx.enc` strictly in RAM and unlock the **Hybrid ML** toggle (`Beat This! small0` + 3-input `hybrid_a3_v3_metrical` + Downbeat-Anchored DP adapting dynamically to `3/4`, `6/8`, `4/4`, etc.).
- **Idle Background Feedback Learning**: When Porgan is open and idle (`>= 60s`, no active job), it quietly inspects recent DAW projects (`.rpp`, `.npr`, `.cpr`) to compare your manual marker adjustments against Porgan's generated snapshots, gradually updating ML vs DSP trust weights. Projects unchanged for 14 days are marked stabilized and skipped automatically.

---

## 4. Silence Cut, Group Alignment & Tempo Grid Snapping

When **Silence Cutting & Fades** is enabled in **`Settings → Silence Cutting`**:

- **3 One-Click Presets**:
  - **Natural** (`-65 dB`, `5.0s` min silence, `20/40 ms` fades, `4.5s` align window, `1 Bar` grid)
  - **Standard** (`-60 dB`, `4.0s` min silence, `15/30 ms` fades, `4.0s` align window, `1 Bar` grid)
  - **Tight** (`-54 dB`, `2.0s` min silence, `10/20 ms` fades, `2.5s` align window, `1/2 Bar` grid)
- **Group Alignment**: Instruments inside the same Bus (e.g., `Kick`, `Snare`, `Hihat` in `DRUM BUS`) align their segment IN and OUT timestamps within the align window (`6.5s` effective window for `DRUM BUS`) so layered parts start and end cleanly together.
- **Tempo Grid Snapping**: Segment IN points snap backward (`floor`) and OUT points snap forward (`ceil`) to the chosen musical division (`1 Bar`, `1/2 Bar`, `1 Beat`, `1/2 Beat`) at the resolved BPM and time signature, then native DAW **Fade-In / Fade-Out** curves are applied.
- Open **Advanced Parameters** to customize exact `dB`, minimum silence duration, pre/post padding, fade durations, or align window values.

---

## 5. Section-Aware Auto Gain-Staging (`-18 LUFS` / `-8 dBFS Peak`)

After creating or organizing a project, Porgan can prompt you to run **Auto Gain-Staging** — or you can switch to the **`Gain-Staging`** tab inside **Organize Project** at any time to load an existing DAW project:
- Measures ITU-R BS.1770-4 K-weighted Integrated Loudness (`0 VU = -18.0 dBFS`) on tonal/melodic tracks and `-8.0 dBFS` Peak on transient Drum/Percussion tracks inside pattern-aligned 8-bar windows.
- Protects sustained notes and phrases using **Phrase-First** boundary shifting (`±1.5 bar`) and anti-mid-note-slicing guards, writing native DAW Clip Gain directly to the project.

---

## 6. Headless CLI & Sidecar

```powershell
# Legacy GUI/CLI entrypoint
python -m engine.legacy_gui --cli "C:\Path\To\Song.npr" --grid-snap bar
python -m engine.legacy_gui --create-from "C:\Path\To\Audio" --target-daw nuendo,flstudio --out-dir "C:\Projects" --create-subfolder --copy-audio

# JSON-Lines sidecar entrypoint
python -m engine.cli default-paths
python -m engine.cli inspect-project --request req.json
python -m engine.cli feedback-status
```

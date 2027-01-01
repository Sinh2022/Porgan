# Supported DAWs & Format Capabilities

| DAW | Extension | Organize Existing | Create from WAV | Folder & Group Routing | Color Sync | Auto-Tempo Update | Native Silence + Fades | Song Structure Markers | Native Clip Gain (Gain-Staging) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Steinberg Nuendo** | `.npr` | ✅ | ✅ | `MFolderTrack` + `MDeviceTrackEvent` (`GroupChannel`) + `OutputBusValue` | ✅ (`braF` color index) | ✅ (`MTempoTrackEvent`) | ✅ (`MAudioEvent` + `MFadeIn`/`MFadeOut`) | ✅ (`MMarkerTrackEvent`) | ✅ (`MAudioEvent` float32) |
| **Steinberg Cubase** | `.cpr` | ✅ | ✅ | Same RIF2 engine as Nuendo | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Image-Line FL Studio 25** | `.flp` | ✅ | ✅ | Playlist Track folders (`id=238`, `grouped=1`) + Dynamic Mixer Inserts (`id=103`/`236`/`235`/`225`) | ✅ (Playlist + Channel + Mixer) | ✅ (`id=156`) | ✅ (80-byte `id=233` clips + `fade_in_ms`/`fade_out_ms`) | ✅ (Playlist Time Markers) | — |
| **Studio One / Bitwig** | `.dawproject` | ✅ | ✅ | `Track` (`contentType="tracks"`) + Bus `Channel` (`role="submix"`) | ✅ | ✅ | ✅ (`Clips` / `Clip` + fades) | ✅ (`<Markers>`) | ✅ (`gain`) |
| **Ableton Live** | `.als` | ✅ | ✅ | `GroupTrack` + `AudioOutputRouting` | ✅ (Track + Clip `ColorIndex`) | ✅ (`Tempo/Manual`) | ✅ (`AudioClip` split + fade edges) | ✅ (`<Locators>`) | ✅ (`SampleVolume`) |
| **Cockos REAPER** | `.rpp` | ✅ | ✅ | Folder `ISBUS 1`/`2` + `PEAKCOL` | ✅ | ✅ (`TEMPO`) | ✅ (`ITEM` split + `FADEIN`/`FADEOUT`) | ✅ (`MARKER`) | ✅ (`VOLPAN`) |
| **Tracktion Waveform** | `.tracktionedit` | ✅ | ✅ | `FOLDERTRACK` hierarchy + `colour` | ✅ | ✅ (`TEMPOSEQUENCE`) | ✅ (`AUDIOCLIP` split + `fadeIn`/`fadeOut`) | ✅ (`<MARKERTRACK>`) | ✅ (`gain`) |
| **Ardour / Harrison Mixbus** | `.ardour` | ✅ | ✅ | Bus `Route` + `IO` sends + `PresentationInfo` ordering | ✅ | ✅ (`TempoMap`) | ✅ (`Region` split + fade lengths) | ✅ (`<Locations>`) | ✅ (`scale-amplitude`) |
| **PreSonus Studio One (Legacy)** | `.song` | Inspection | — | Recommends `.dawproject` export | — | — | — | — | — |

## Format-Specific Notes

- **Nuendo / Cubase (`.npr` / `.cpr`)**: Binary RIF2 `ARCH` parser/rebuilder preserves project integrity (`0` crossings, `0` forward `REF`s, gapped-ID `MRoot` track table resolution, nested `MFolderTrack` `tGgF` shift preservation, multi-lane `MAutomationNode` / inline `PAudioClip` pointer shifting, and synchronized `ElastiquePreset` pointers), writes visible `MMarkerTrackEvent` ("SONG STRUCTURE") tracks with remapped `FAttributes` REFs, reads user markers back via `read_nuendo_markers()` for optional idle feedback learning, and updates per-clip float32 clip gain cleanly alongside `MFadeIn`/`MFadeOut`. Unnamed tracks fall back to their linked audio clip filename.
- **REAPER (`.rpp`)**: Depth-aware block parser supporting folder `ISBUS 1`/`2`, `MARKER` read/write (also powering optional idle structure feedback learning), `ITEM` splits with `FADEIN`/`FADEOUT`, and `VOLPAN` clip gain.
- **FL Studio (`.flp`)**: Pure-Python TLV parser/writer supports FL Studio 25 Playlist Tracks (`id=238`, `43`, `239`), dynamic Mixer Insert counts (`id=103`), and Playlist Time Markers (`148..205`). Channels are linked cleanly to dedicated Mixer Inserts and routed into Bus Inserts.
- **Studio One (`.song`)**: Dropping `.song` parses `song.xml` track names and guides exporting `.dawproject` from Studio One 6.5+/7 for full round-trip editing.

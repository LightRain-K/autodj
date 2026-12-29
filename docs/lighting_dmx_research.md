# Per-track lighting + DMX output — research report

## 1. How per-track light programming is done

| Approach | Binding | Pros | Cons |
|---|---|---|---|
| **Scripted timeline** (SoundSwitch) | One show per track; cues on a bar/beat timeline; bound by an embedded metadata tag; playback follows playhead, beatgrid, faders. | Exact; follows seek, loop, scratch, pitch. | Authoring cost; needs an accurate grid. |
| **Autoloops** | 8/16/32/64/128-bar beat-quantised scenes cycling on the grid. | Zero authoring; works on streaming. | Generic. |
| **Auto-script** | Offline analysis of phrases/instrumentation generates cues, stored like a script. | Cheap starting point. | Musical but not intentional. |
| **OS2L** (VDJ → QLC+/MagicQ) | DJ app streams `beat`/`bpm`/`pos` + `btn`/`cmd`; DMX app runs its own loops. | Simple, app-agnostic. | No cue data, no track title/time; one packet per beat, receiver must interpolate. |
| **SMPTE/LTC** | Console chases TC; each track has a start offset. | Frame-accurate, survives pitch/seek. | Extra audio channel; cues live in console. |
| **Ableton Link** | Tempo + beat/phase over LAN, optional transport/arrangement position. | Good for Resolume/visuals. | No cues. |
| **Audio S2L** | Detect beats from output. | Works with anything. | Octave errors, misses, latency. |

**Recommendation:** per-track **cue list in beats relative to the grid**, rendered every frame from the authoritative playhead (`beat = anchor_beat + (pos_s - anchor_s) * bpm/60`) — never by stepping on beat callbacks. Use position for section cues (intro/drop/break/outro), phase for beat FX, and a small autoloop bank as fallback. For transitions, render two deck layers and blend by upfader/crossfader gain (SoundSwitch's model); never HTP-sum two beat phases.

## 2. Cue data model

```json
{"schema":1,"track_id":"sha1:…","bpm":124.0,
 "grid":{"anchor_ms":1234,"anchor_beat":0,"beats_per_bar":4,
         "tempo_map":[{"beat":0,"bpm":124.0}]},
 "sections":[{"name":"drop","start_beat":64,"end_beat":128}],
 "mix":{"in_beat":16,"out_beat":240,"loop":[64,96]},
 "cues":[{"id":"c1","at_beat":64.0,"quantize":0.25,
   "target":{"kind":"sequence","name":"drop_chase"},
   "fade_in_beats":0.5,"hold":"until_next","fade_out_beats":1.0,
   "layer":"base","priority":10,"params":{"color":"#ff0040"}}],
 "fallback_bank":"house_8bar"}
```

- **Resolution:** beats as `float`, snapped to 1/16 beat (≈30 ms at 125 BPM); optional `at_ms` for non-musical hits, but beats are canonical so pitch/loop stay correct.
- **Hold/fade:** `hold: "until_next" | beats`; fades in beats (stretch with tempo); easing evaluated at render time. Layers `base`/`accent`/`override`, LTP by priority, HTP within a layer.
- **Sequences:** cue references a named sequence (steps with beat durations), not baked channels; params (color/position/dimmer) separate so re-patching doesn't invalidate shows.
- **Storage:** sidecar JSON or SQLite keyed by `track_id`, optionally mirrored in an ID3 `TXXX` frame like SoundSwitch. Validate `track_id` + grid on load; if the grid changed, re-anchor instead of dropping cues.

## 3. OS2L cheat-sheet

TCP/IP, JSON; DMX software is the DNS-SD provider (`_os2l._tcp`), audio app the client. VDJ: `os2lDirectIp=host:port`, `os2lBeatOffset` (ms). Newline-delimited JSON in practice.

| Message | Fields |
|---|---|
| Beat | `{"evt":"beat","change":false,"pos":42,"bpm":120.0,"strength":0.9}` — `pos % 4 == 0` on bars, `% 16` on phrases; `change` = BPM/phase changed; `strength` optional 0–100. |
| Button | `{"evt":"btn","name":"blackout","state":"on","page":"*"}` (page: `*` all, `-` current). |
| Command | `{"evt":"cmd","id":42,"param":100.0}` (0–100). |
| Feedback (DMX → audio) | `{"evt":"feedback","name":"program1","state":"on"}`. |

VDJ extension seen in the wild: `{"evt":"subscribe","trigger":["crossfader","get_time"]}` → `{"evt":"subscribed",…}`; undocumented, and only `beat`+`strength` arrive by default. No standard title/position — send your own OSC/UDP JSON if needed. *Sources: [os2l.org](https://os2l.org/), [QLC+](https://docs.qlcplus.org/v4/plugins/os2l), [VDJ options](https://virtualdj.com/manuals/virtualdj/appendix/optionslist.html), [VDJ forum](https://virtualdj.com/forums/261216/VirtualDJ_Technical_Support/Extended_OS2L_parameters_in_VirtualDJ.html).*

## 4. Art-Net ArtDMX layout + checklist

UDP port **6454**; 18-byte header:

| Off | Size | Field |
|---|---|---|
| 0 | 8 | `"Art-Net\0"` |
| 8 | 2 | OpCode `0x5000`, little-endian (`00 50`) |
| 10 | 1 | ProtVerHi `0` |
| 11 | 1 | ProtVerLo `14` |
| 12 | 1 | Sequence `1–255`; `0` disables reordering |
| 13 | 1 | Physical (0) |
| 14 | 1 | SubUni = low 8 bits of Port-Address |
| 15 | 1 | Net = high 7 bits |
| 16 | 2 | Length, **big-endian**, even, 2–512 |
| 18 | n | channels 1…n (no start code) |

Port-Address = `Net*256 + SubNet*16 + Universe` (0 deprecated; use ≥1).

Checklist:
- **Unicast** to the node's IP:6454; Art-Net 4 forbids broadcast ArtDMX. `ArtPoll` every 2.5–3 s if you implement discovery.
- Sequence **1→255, wrap to 1, never 0**. Current `ArtNetSender` uses `(seq+1) % 256`, so it emits 0 every 256 frames; some nodes treat 0 as reset and drop the frame → periodic flicker.
- Length even and 512; pad short universes. Pack Net/SubUni correctly (a flat 16-bit write works here); remember UI universes are often 1-based.
- Send continuously at 30–40 Hz even when static; one socket, prebuilt buffer, non-blocking, errors swallowed but counted.
- Multiple universes → finish with `ArtSync`; irrelevant for one universe.

## 5. OpenDMX checklist

- FTDI USB-serial: **250000 baud, 8N2**, no parity/flow control.
- **Break ≥88 µs** (use 100–176), **MAB ≥8 µs** (16 common), then `0x00` + 512 slots, then a mark-before-break gap.
- 513 bytes × 11 bits / 250000 ≈ **22.6 ms** → max ≈44 Hz. Run **30–40 Hz**; <20 Hz looks steppy.
- pyserial: `break_condition=True; sleep(0.0001); False; sleep(0.000012); write(frame)` in one call. QLC+ uses 110 µs break / 16 µs MAB.
- OpenDMX has **no frame buffer** and Windows break timing is jittery. Lower the FTDI **latency timer from 16 ms to 1–2 ms** (Device Manager → COM port → Advanced). Prefer a buffered node (DMX USB Pro) or Art-Net for reliability.
- If break isn't honoured, the known fallback is a low baud rate + `0x00`; verify with a scope.
- Full-frame writes only; a truncated frame leaves trailing channels stale. Flush/resync on `write_timeout`.

## 6. Failure modes and fixes

- **Drift:** don't accumulate beats per callback; recompute from the playhead each frame. 0.1 BPM error ≈ 1 beat/8 min. Re-anchor on tempo changes so phase doesn't jump.
- **Latency:** detection + audio buffer + DMX frame + fixture processing = 20–60 ms. Measure once, apply an offset (VDJ exposes `os2lBeatOffset`).
- **Track changes:** switch cue source at the mix point, not at load; crossfade deck layers by fader gain.
- **Jitter:** `sleep(1/30)` drifts; Windows timer granularity is ~15.6 ms. Use a `perf_counter()` deadline, `timeBeginPeriod(1)`/waitable timer, preallocated buffers, no per-frame allocation, render off the Qt thread.
- **Thread safety:** producer writes 512 bytes under a lock (or double-buffer + event); output thread copies, releases the lock, then does socket/serial I/O. Never touch Qt from the DMX thread.
- **Flicker:** dropped frames (OpenDMX/USB), sequence wrap to 0, universe 0, broadcast storms, partial writes, sending only on change.
- **Windows USB:** COM renumbering, port already open, VCP vs D2XX conflict, USB selective suspend, unpowered hubs.

## 7. Preview

Make `render(t)` a pure function of time/state. Then scrub a virtual clock in the UI with a 2D fixture view or 512-channel bars; render whole tracks offline at 10–30 fps to a strip without touching live DMX; optionally use a separate preview universe (sACN has a Preview_Data flag). Preview, live output and tests share one path.

**sACN verdict:** skip for now. It adds priority/backup and multicast but needs IGMP-snooped networks and has no discovery/RDM; Art-Net is ubiquitous in budget nodes.

*Sources: [Art-Net 4](https://art-net.org.uk/downloads/art-net.pdf), [Art-Net vs sACN](https://www.dmxdesktop.com/guides/art-net-vs-sacn), [ENTTEC latency](https://support.enttec.com/dmx/usbdmx/latency-on-usb-to-dmx-product), [QLC+ timing](https://github.com/mcallegari/qlcplus/issues/1656), [pySerial](https://pyserial.readthedocs.io/en/latest/pyserial_api.html), [FTDI latency timer](https://www.ftdichip.com/Support/Knowledgebase/an232b_04adjlatency.htm), [Ableton Link](https://ableton.github.io/link/), [SoundSwitch](https://support.soundswitch.com/en/support/solutions/articles/69000847410-soundswitch-what-is-soundswitch-), [Autoscript/metadata](https://support.soundswitch.com/en/support/solutions/articles/69000847098-soundswitch-autoscripting-audio-files-playlists-and-crates), [LTC](https://layersoftime.studio/software/singularity/docs/rigs/ltc-console).*

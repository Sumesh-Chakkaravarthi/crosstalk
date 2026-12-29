"""Cinema-grade 4K (3840x2160) WebGL2 demo recorder synchronized to Apple voiceover.

Captures native Retina 4K (1920x1080 @ device_scale_factor=2) via Google Chrome +
Playwright CDP, choreographs all 7 3D Observatory acts + live FastAPI state changes
to match `timeline.json` to the millisecond, and muxes directly with the studio-
mastered Daniel (English UK) voiceover + subtle optical ambient underscore into
a web-streamable H.264 MP4 (< 60s), plus a crisp 4K poster PNG and README preview GIF.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

FFMPEG = "/opt/homebrew/bin/ffmpeg"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AUDIO_DIR = Path(
    "/Users/sumesh/.gemini/antigravity/brain/a0de635e-99cc-4d20-9d69-a8616a6c2712/scratch/audio"
)
TIMELINE_PATH = AUDIO_DIR / "timeline.json"
ASSETS_DIR = Path("assets")
OUT_MP4 = ASSETS_DIR / "crosstalk_4k_demo.mp4"
OUT_POSTER = ASSETS_DIR / "demo_poster_4k.png"
OUT_GIF = ASSETS_DIR / "demo_preview.gif"

URL = "http://127.0.0.1:8080/"
FPS = 24


def ease_in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def inject_cinema_overlays(page) -> None:
    """Inject crisp minimal Apple-keynote title, subtle watermark chip, and end card."""
    page.evaluate(
        """() => {
          const style = document.createElement('style');
          style.textContent = `
            #cinema-open, #cinema-end {
              position: fixed; inset: 0; z-index: 80; pointer-events: none;
              display: flex; flex-direction: column; align-items: center; justify-content: center;
              transition: opacity 0.65s cubic-bezier(0.22, 1, 0.36, 1);
            }
            #cinema-open {
              opacity: 0;
              background: radial-gradient(circle at 50% 48%, rgba(3,6,12,0.12) 0%, rgba(3,6,12,0.72) 100%);
            }
            #cinema-end {
              opacity: 0;
              background: radial-gradient(circle at 50% 50%, rgba(4,9,18,0.82) 0%, rgba(2,5,10,0.96) 100%);
              backdrop-filter: blur(18px);
            }
            .cin-kicker {
              font-family: "JetBrains Mono", "SF Mono", Menlo, monospace;
              font-size: 13px; letter-spacing: 0.28em; text-transform: uppercase;
              color: #38bdf8; margin-bottom: 14px;
            }
            .cin-title {
              font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
              font-size: 86px; font-weight: 700; letter-spacing: 0.24em;
              color: #f8fafc; text-shadow: 0 0 60px rgba(56,189,248,0.35);
              margin: 0;
            }
            .cin-sub {
              font-family: "Inter", -apple-system, sans-serif;
              font-size: 22px; font-weight: 400; color: #cbd5e1;
              margin-top: 18px; letter-spacing: 0.02em;
            }
            .cin-url {
              font-family: "JetBrains Mono", "SF Mono", monospace;
              font-size: 16px; color: #10b981; margin-top: 28px;
              padding: 10px 22px; border-radius: 999px;
              border: 1px solid rgba(16,185,129,0.45);
              background: rgba(16,185,129,0.10);
              letter-spacing: 0.05em;
            }
            .cin-disc {
              font-family: "JetBrains Mono", "SF Mono", monospace;
              font-size: 12px; color: #fbbf24; margin-top: 18px;
              letter-spacing: 0.14em; text-transform: uppercase;
            }
            #cinema-sub-bar {
              position: fixed; bottom: 26px; left: 50%; transform: translateX(-50%);
              z-index: 75; pointer-events: none;
              font-family: "Inter", -apple-system, sans-serif;
              font-size: 17px; font-weight: 500; color: #f8fafc;
              background: rgba(4, 9, 18, 0.78);
              border: 1px solid rgba(148,184,224,0.22);
              backdrop-filter: blur(16px);
              padding: 10px 24px; border-radius: 999px;
              opacity: 0; transition: opacity 0.35s ease;
              box-shadow: 0 10px 30px rgba(0,0,0,0.45);
              white-space: nowrap;
            }
          `;
          document.head.appendChild(style);

          const openEl = document.createElement('div');
          openEl.id = 'cinema-open';
          openEl.innerHTML = `
            <div class="cin-kicker">Causal-ML Clinical AI Monitoring</div>
            <h1 class="cin-title">CROSSTALK</h1>
            <div class="cin-sub">When Model A works, Model B can look broken.</div>
          `;
          document.body.appendChild(openEl);

          const endEl = document.createElement('div');
          endEl.id = 'cinema-end';
          endEl.innerHTML = `
            <div class="cin-kicker">Open Source · Live Interactive 3D Demo</div>
            <h1 class="cin-title">CROSSTALK</h1>
            <div class="cin-sub">Causal Interaction Estimation for Concurrently Deployed Clinical AI</div>
            <div class="cin-url">sumesh-chakkaravarthi.github.io/crosstalk</div>
            <div class="cin-disc">Research Software Only · Not a Medical Device</div>
          `;
          document.body.appendChild(endEl);

          const subEl = document.createElement('div');
          subEl.id = 'cinema-sub-bar';
          document.body.appendChild(subEl);
        }"""
    )


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tl = json.loads(TIMELINE_PATH.read_text())
    total_sec = float(tl["total_sec"])
    segs = {s["id"]: s for s in tl["segments"]}
    master_wav = tl["master_wav"]
    n_frames = math.ceil(total_sec * FPS)
    print(
        f"Recording {total_sec:.2f}s @ {FPS} fps = {n_frames} frames at 3840x2160 (4K UHD)...",
        flush=True,
    )

    # Hardware-accelerated Apple Silicon VideoToolbox 4K UHD (3840x2160) H.264 + AAC
    ff_cmd = [
        FFMPEG,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-c:v",
        "mjpeg",
        "-i",
        "-",
        "-i",
        master_wav,
        "-vf",
        "scale=3840:2160:flags=lanczos,unsharp=3:3:0.32:3:3:0.0",
        "-c:v",
        "h264_videotoolbox",
        "-b:v",
        "9500k",
        "-maxrate",
        "14000k",
        "-bufsize",
        "24000k",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-allow_sw",
        "1",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        "48000",
        "-shortest",
        "-movflags",
        "+faststart",
        str(OUT_MP4),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None

    state = {
        "act": -1,
        "hud_hidden": True,
        "world": "on",
        "preset": "false_drift_gate_trap",
        "cds_sent_1": False,
        "cds_sent_2": False,
        "poster_saved": False,
        "mid_seismo": False,
    }

    t_wall0 = time.perf_counter()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME_PATH,
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
                "--disable-dev-shm-usage",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(1400)
        inject_cinema_overlays(page)
        cdp = context.new_cdp_session(page)
        cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 95})

        # Hide HUD for dramatic pure-3D cold open
        page.evaluate(
            """() => {
              document.body.classList.add('hud-hidden');
              document.getElementById('cinema-open').style.opacity = '1';
              window.__crosstalk.selectPreset('false_drift_gate_trap', false);
              window.__crosstalk.switchAct(0);
            }"""
        )
        state["act"] = 0

        s0 = segs["00_open"]
        s1 = segs["01_problem"]
        s2 = segs["02_river"]
        s3 = segs["03_coverage"]
        s4 = segs["04_gate"]
        s5 = segs["05_standards"]

        # Exact camera glide helper + deterministic orbit
        def set_cam_orbit(cx: float, cy: float, cz: float, tx: float, ty: float, tz: float) -> None:
            page.evaluate(
                f"""() => {{
                  const app = window.__crosstalk;
                  app.camLerpActive = false;
                  app.camera.position.set({cx:.3f}, {cy:.3f}, {cz:.3f});
                  app.controls.target.set({tx:.3f}, {ty:.3f}, {tz:.3f});
                  app.controls.update();
                }}"""
            )

        for idx in range(n_frames):
            t = idx / FPS

            # ── Scene 0: Cold Open (pure 3D Theatre + CROSSTALK hero title) ────
            if t < s0["scene_end"]:
                u = t / max(0.01, s0["scene_end"])
                if t > 0.35 and u > 0.72:
                    page.evaluate(
                        "() => { document.getElementById('cinema-open').style.opacity = '0'; }"
                    )
                ang = -0.35 + 0.55 * ease_in_out(u)
                r = 21.5 - 2.2 * u
                set_cam_orbit(math.sin(ang) * r, 7.6 - 0.8 * u, math.cos(ang) * r, 0, 1.8, 0)

            # ── Scene 1: Problem (Act I, HUD on, toggle Δ Diff midway) ─────────
            elif t < s1["scene_end"]:
                u = (t - s0["scene_end"]) / max(0.01, s1["scene_end"] - s0["scene_end"])
                if state["hud_hidden"]:
                    page.evaluate(
                        "() => { document.body.classList.remove('hud-hidden'); document.getElementById('cinema-open').style.opacity = '0'; }"
                    )
                    state["hud_hidden"] = False
                if u > 0.45 and state["world"] != "delta":
                    page.evaluate(
                        "() => { window.__crosstalk.scenes.setWorldMode('delta'); document.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b.dataset.world==='delta')); }"
                    )
                    state["world"] = "delta"
                ang = 0.20 - 0.52 * ease_in_out(u)
                r = 23.0 - 1.5 * u
                set_cam_orbit(math.sin(ang) * r, 8.2, math.cos(ang) * r, 0, 1.6, 0)
                if not state["poster_saved"] and u > 0.55:
                    page.screenshot(path=str(OUT_POSTER), type="png")
                    state["poster_saved"] = True

            # ── Scene 2: Act II Counterfactual Twin River ──────────────────────
            elif t < s2["scene_end"]:
                u = (t - s1["scene_end"]) / max(0.01, s2["scene_end"] - s1["scene_end"])
                if state["act"] != 1:
                    page.evaluate(
                        "() => { window.__crosstalk.scenes.setWorldMode('on'); window.__crosstalk.switchAct(1); }"
                    )
                    state["act"] = 1
                page.evaluate(
                    f"() => {{ window.__crosstalk.scenes.setTimeCursor({u:.3f}); "
                    f"document.getElementById('scrubber-time').value = {round(u * 12)}; "
                    f"document.getElementById('lbl-time').textContent = 'T = {round(u * 12)} / 12'; }}"
                )
                ang = -0.32 + 0.68 * ease_in_out(u)
                set_cam_orbit(
                    math.sin(ang) * 23.0,
                    6.2 + 0.8 * math.sin(u * math.pi),
                    math.cos(ang) * 23.0,
                    0,
                    1.0,
                    0,
                )

            # ── Scene 3: Act III Coverage Manifold & Fuzzy-RD Cliff ────────────
            elif t < s3["scene_end"]:
                u = (t - s2["scene_end"]) / max(0.01, s3["scene_end"] - s2["scene_end"])
                if state["act"] != 2:
                    page.evaluate("() => { window.__crosstalk.switchAct(2); }")
                    state["act"] = 2
                ang = 0.34 - 0.68 * ease_in_out(u)
                set_cam_orbit(math.sin(ang) * 23.5, 9.6 - 0.9 * u, math.cos(ang) * 23.5, 0, 1.5, 0)

            # ── Scene 4: Act IV Retraining Gate (HOLD Emerald → OPEN Crimson!) ─
            elif t < s4["scene_end"]:
                u = (t - s3["scene_end"]) / max(0.01, s4["scene_end"] - s3["scene_end"])
                if state["act"] != 3:
                    page.evaluate(
                        "() => { window.__crosstalk.selectPreset('false_drift_gate_trap', false); window.__crosstalk.switchAct(3); }"
                    )
                    state["act"] = 3
                if u > 0.34 and state["preset"] != "true_drift_plus_interaction":
                    page.evaluate(
                        "() => { window.__crosstalk.selectPreset('true_drift_plus_interaction', false); }"
                    )
                    state["preset"] = "true_drift_plus_interaction"
                ang = -0.22 + 0.44 * ease_in_out(u)
                r = 21.0 - 2.6 * math.sin(u * math.pi)
                set_cam_orbit(math.sin(ang) * r, 4.8 + 0.8 * u, math.cos(ang) * r, 0, 2.2, 0)

            # ── Scene 5: Act V Shapley Prism → Act VI Seismometer & MDE ────────
            elif t < s5["scene_end"]:
                u = (t - s4["scene_end"]) / max(0.01, s5["scene_end"] - s4["scene_end"])
                if u < 0.46:
                    if state["act"] != 4:
                        page.evaluate("() => { window.__crosstalk.switchAct(4); }")
                        state["act"] = 4
                    uu = u / 0.46
                    ang = 0.55 - 0.95 * ease_in_out(uu)
                    set_cam_orbit(math.sin(ang) * 18.0, 6.4, math.cos(ang) * 18.0, 0, 1.7, 0)
                else:
                    if not state["mid_seismo"]:
                        page.evaluate("() => { window.__crosstalk.switchAct(5); }")
                        state["act"] = 5
                        state["mid_seismo"] = True
                    uu = (u - 0.46) / 0.54
                    ang = -0.25 + 0.50 * ease_in_out(uu)
                    set_cam_orbit(math.sin(ang) * 23.8, 8.6, math.cos(ang) * 23.8, 0, 1.5, 0)

            # ── Scene 6: Act VII ELAIA + Live CDS Hooks Packets + End Card ─────
            else:
                u = (t - s5["scene_end"]) / max(0.01, total_sec - s5["scene_end"])
                if state["act"] != 6:
                    page.evaluate("() => { window.__crosstalk.switchAct(6); }")
                    state["act"] = 6
                if u > 0.14 and not state["cds_sent_1"]:
                    page.evaluate("() => { window.__crosstalk.scenes.spawnCDSPacket('accepted'); }")
                    state["cds_sent_1"] = True
                if u > 0.30 and not state["cds_sent_2"]:
                    page.evaluate(
                        "() => { window.__crosstalk.scenes.spawnCDSPacket('overridden'); }"
                    )
                    state["cds_sent_2"] = True
                if u > 0.46:
                    page.evaluate(
                        "() => { document.getElementById('cinema-end').style.opacity = '1'; document.body.classList.add('hud-hidden'); }"
                    )
                ang = -0.18 + 0.36 * ease_in_out(u)
                set_cam_orbit(math.sin(ang) * 20.0, 5.8, math.cos(ang) * 20.0, 0, 1.8, 0)

            shot = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 93})
            ff.stdin.write(base64.b64decode(shot["data"]))
            if idx % 60 == 0 or idx == n_frames - 1:
                elapsed = time.perf_counter() - t_wall0
                print(
                    f"  Frame {idx + 1}/{n_frames} (t={t:.1f}s) | wall={elapsed:.1f}s", flush=True
                )

        browser.close()

    ff.stdin.close()
    rc = ff.wait()
    assert rc == 0, f"ffmpeg failed with exit code {rc}"

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Wrote 4K MP4 -> {OUT_MP4} ({size_mb:.2f} MB)")

    # Generate lightweight README animated preview GIF (720p, 10 fps, palette-optimized)
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            "6.0",
            "-t",
            "12.0",
            "-i",
            str(OUT_MP4),
            "-vf",
            "fps=8,scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer",
            str(OUT_GIF),
        ],
        check=True,
    )
    gif_mb = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"Wrote README preview GIF -> {OUT_GIF} ({gif_mb:.2f} MB)")


if __name__ == "__main__":
    main()

"""The viewframe slider page: for every viewframe, a before/after slider (left = real, right = sim, or the voxel
render with a toggle), its name and why, under a header line for the round and status.

    python build_slider_page.py ROUND_DIR OUTDIR [--viewframes FILE] [--round "round 0"] [--status "..."] \\
        [--sim-note "..."] [--quality 80]

ROUND_DIR is render_viewframes.py's output. Writes OUTDIR/index.html (standalone page), OUTDIR/viewframe_sliders.js
(the reusable component: mountViewframeSliders(container, data), copy it into another page and pass the same data)
and OUTDIR/img/<name>_{real,sim,vox}.jpg. Publish with the Artifact tool: file_path=OUTDIR/index.html and files =
viewframe_sliders.js plus every img/*.jpg.
"""

import argparse
import html
import json
from pathlib import Path
import shutil

import cv2

PAGE = """<meta charset="utf-8">
<title>Viewframe Sliders</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>
    :root {
        --bg: #f3f4f6;
        --ink: #1c2027;
        --muted: #5b6372;
        --line: #c9ced8;
        --accent: #c9821f;
        --on-accent: #16130d;
        --vfs-ink: var(--ink);
        --vfs-muted: var(--muted);
        --vfs-line: var(--line);
        --vfs-accent: var(--accent);
        --vfs-on-accent: var(--on-accent);
        --vfs-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
    }
    @media (prefers-color-scheme: dark) {
        :root:not([data-theme="light"]) {
            color-scheme: dark;
            --bg: #121419;
            --ink: #e6e8ee;
            --muted: #9aa2b1;
            --line: #353a45;
            --accent: #e8a33d;
        }
    }
    :root[data-theme="dark"] {
        color-scheme: dark;
        --bg: #121419;
        --ink: #e6e8ee;
        --muted: #9aa2b1;
        --line: #353a45;
        --accent: #e8a33d;
    }
    body { background: var(--bg); color: var(--ink); font: 15px/1.5 "IBM Plex Sans", system-ui, sans-serif }
    main { max-width: 1100px; min-width: 0; margin: 0 auto; padding-inline: 16px; padding-block: 20px 48px; display: grid; gap: 22px }
    header { display: grid; gap: 6px }
    h1 { font: 600 22px/1.2 "IBM Plex Mono", ui-monospace, monospace; margin: 0; text-wrap: balance }
    .status { font: 500 13px/1.4 "IBM Plex Mono", ui-monospace, monospace; color: var(--accent) }
    .lede { color: var(--muted); max-width: 68ch; margin: 0 }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center }
    .controls button { font: 500 12px/1 "IBM Plex Mono", ui-monospace, monospace; padding: 8px 11px; border-radius: 6px;
        border: 1px solid var(--line); background: transparent; color: var(--ink); cursor: pointer }
    .controls button[aria-pressed="true"] { background: var(--accent); color: var(--on-accent); border-color: var(--accent) }
    .controls button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px }
</style>
<main>
    <header>
        <div class="status" id="status">__STATUS__</div>
        <h1>__TITLE__</h1>
        <p class="lede">Drag across an image: left of the divider is the real camera frame, right is the sim rendered
        from the same pose with the same lens. Switch the right side to the colored voxel map to check the camera
        model: its outlines should sit on the real ones.</p>
        <div class="controls">
            <button type="button" id="all-sim">all: sim</button>
            <button type="button" id="all-vox">all: voxels</button>
            <button type="button" id="bright" aria-pressed="false">brighten night frames</button>
        </div>
    </header>
    <div id="sliders"></div>
</main>
<script src="viewframe_sliders.js"></script>
<script>
const DATA = __DATA__
const sliders = mountViewframeSliders(document.getElementById("sliders"), DATA)
document.getElementById("all-sim").addEventListener("click", () => sliders.setPanel("sim"))
document.getElementById("all-vox").addEventListener("click", () => sliders.setPanel("voxels"))
const brightButton = document.getElementById("bright")
brightButton.addEventListener("click", () => {
    const on = brightButton.getAttribute("aria-pressed") !== "true"
    brightButton.setAttribute("aria-pressed", String(on))
    sliders.setBright(on)
})
</script>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("round_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--viewframes", type=Path, help="default: ROUND_DIR/../viewframes.json")
    parser.add_argument("--title", default="Viewframes: real vs sim")
    parser.add_argument("--round", default="round 0")
    parser.add_argument("--status", default="")
    parser.add_argument("--sim-note", default="no sim render for this round")
    parser.add_argument("--quality", type=int, default=80)
    args = parser.parse_args()

    views = json.loads((args.viewframes or args.round_dir.parent / "viewframes.json").read_text())["viewframes"]
    images = args.out / "img"
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)
    entries = []
    for view in views:
        folder = args.round_dir / view["name"]
        if not (folder / "real.jpg").exists():
            continue
        entry = {"name": view["name"], "why": view.get("why", ""), "alongM": view.get("along_m"),
                 "real": None, "sim": None, "voxels": None}
        for key, source, suffix in (("real", "real.jpg", "real"), ("sim", "sim.png", "sim"), ("voxels", "voxels.png", "vox")):
            if (folder / source).exists():
                target = images / f"{view['name']}_{suffix}.jpg"
                cv2.imwrite(str(target), cv2.imread(str(folder / source)), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                entry[key] = f"img/{target.name}"
        entries.append(entry)
    status = f"{args.round}" + (f": {args.status}" if args.status else "")
    page = (PAGE.replace("__TITLE__", html.escape(args.title)).replace("__STATUS__", html.escape(status))
            .replace("__DATA__", json.dumps({"viewframes": entries, "simNote": args.sim_note}, indent=1)))
    (args.out / "index.html").write_text(page)
    shutil.copy(Path(__file__).with_name("viewframe_sliders.js"), args.out / "viewframe_sliders.js")
    size = sum(p.stat().st_size for p in images.iterdir())
    print(f"{len(entries)} viewframes -> {args.out / 'index.html'} ({size / 1e6:.1f} MB of images)")


if __name__ == "__main__":
    main()

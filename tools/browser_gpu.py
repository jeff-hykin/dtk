#!/usr/bin/env python3
"""Headless Chromium that draws WebGL on the GPU, and refuses to run when it would draw on the CPU."""

import argparse
import json
import os
import platform
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

USAGE = """Headless Chromium falls back to SwiftShader (software WebGL) unless it gets the right flags; a live 3D
page (the dim-controller lidar map) then takes 4+ cores. The flags per platform live in browser_gpu.json.

  dtk browser_gpu check [URL] [--cdp http://127.0.0.1:9222]   print the WebGL renderer; exit 1 when it is software
  dtk browser_gpu flags [--json]                               this platform's GPU launch flags
  dtk browser_gpu record URL OUT.webm --seconds N [--domain D] [--run-id R] [--size 1600x900] [--shot-every S] [--nice 10]
                                                               record a page (dim-controller by default) to a webm
  dtk browser_gpu shot URL OUT.png [--wait S] [--size WxH]     one screenshot
  dtk browser_gpu bench [--seconds 20] [--points-per-second 250000] [--capacity 500000] [--flags gpu|alt|old|none] [--no-record]
                                                               a WebGL point-cloud page: fps and the browser's CPU
  dtk browser_gpu run SCRIPT.py [ARGS]                         run your own Playwright (python) script with every
                                                               chromium launch given the GPU flags and checked
  dtk controller_record ...                                    the same as `dtk browser_gpu record ...`

From python: `import browser_gpu; browser = browser_gpu.launch(playwright)` (sys.path: `dirname $(dtk where browser_gpu)`).
Ubuntu newer than Playwright knows (26.04): PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64 is set for you.
"""
CONFIG = json.loads(Path(__file__).with_name("browser_gpu.json").read_text())
PLATFORM = "darwin" if sys.platform == "darwin" else "linux"
# the flags the old capture scripts used: GPU on macOS, SwiftShader on Linux
OLD_FLAGS = ["--use-gl=angle", "--use-angle=gl", "--enable-gpu", "--ignore-gpu-blocklist"]
RENDERER_JS = """() => {
    const canvas = document.createElement('canvas')
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl')
    if (!gl) { return 'no webgl' }
    const info = gl.getExtension('WEBGL_debug_renderer_info')
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)
}"""


class SoftwareWebGL(RuntimeError):
    pass


def ubuntu_override():
    """Playwright refuses Ubuntu releases it does not know yet; the 24.04 build runs fine on them."""
    if PLATFORM != "linux" or "PLAYWRIGHT_HOST_PLATFORM_OVERRIDE" in os.environ:
        return
    try:
        release = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
    except OSError:
        return
    version = release.get("VERSION_ID", "").strip('"')
    if release.get("ID") == "ubuntu" and version and float(version) > 24.04:
        os.environ["PLAYWRIGHT_HOST_PLATFORM_OVERRIDE"] = f"ubuntu24.04-{'arm64' if platform.machine() in ('aarch64', 'arm64') else 'x64'}"


def gpu_flag_sets():
    return CONFIG[PLATFORM]


def is_software(renderer):
    lowered = renderer.lower()
    return renderer == "no webgl" or any(name in lowered for name in CONFIG["software_renderers"])


def renderer_of(browser):
    page = browser.new_page()
    try:
        return page.evaluate(RENDERER_JS)
    finally:
        page.close()


def software_message(renderer, tried):
    hint = "is an NVIDIA driver and its Vulkan ICD (/usr/share/vulkan/icd.d/nvidia_icd.json) installed?" if PLATFORM == "linux" else "is this a VM without a GPU?"
    return f"browser_gpu: headless Chromium is drawing WebGL on the CPU ({renderer}) with every flag set tried ({len(tried)}); refusing to run. {hint}"


def launch_installing(playwright, **options):
    """chromium.launch, installing Playwright's Chromium first when this Playwright version has none yet."""
    try:
        return playwright.chromium.launch(**options)
    except Exception as error:
        if "Executable doesn't exist" not in str(error):
            raise
    import subprocess
    print("browser_gpu: installing Playwright's Chromium (once per Playwright version)", file=sys.stderr, flush=True)
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium", "chromium-headless-shell"], check=True)
    return playwright.chromium.launch(**options)


def launch(playwright, headless=True, args=(), allow_software=False, **options):
    """chromium.launch with the GPU flags; tries each flag set and raises SoftwareWebGL if every one draws on the CPU."""
    ubuntu_override()
    tried = []
    for flags in gpu_flag_sets():
        browser = launch_installing(playwright, headless=headless, args=[*flags, *args], **options)
        renderer = renderer_of(browser)
        tried.append((flags, renderer))
        if not is_software(renderer):
            browser.gpu_renderer = renderer
            return browser
        browser.close()
    if allow_software:
        browser = playwright.chromium.launch(headless=headless, args=list(args), **options)
        browser.gpu_renderer = renderer_of(browser)
        return browser
    raise SoftwareWebGL(software_message(tried[-1][1], tried))


def child_processes():
    import psutil
    try:
        return psutil.Process().children(recursive=True)
    except psutil.Error:
        return []


class CpuMeter:
    """CPU of every process this one started (Chromium, the Playwright driver, its ffmpeg), in cores; call sample() often so a process that exits (a crashed GPU process) still counts."""

    def __init__(self):
        self.start_wall = time.monotonic()
        self.start = self.totals()
        self.seen = dict(self.start)

    def totals(self):
        import psutil
        totals = {}
        for process in child_processes():
            try:
                times = process.cpu_times()
                name = process.name().lower()
            except psutil.Error:
                continue
            kind = "chromium" if ("chrom" in name or "headless" in name) else name
            totals[(process.pid, kind)] = times.user + times.system
        return totals

    def sample(self):
        self.seen.update(self.totals())

    def cores(self):
        self.sample()
        wall = time.monotonic() - self.start_wall
        by_kind = {}
        for (pid, kind), seconds in self.seen.items():
            by_kind[kind] = by_kind.get(kind, 0) + seconds - self.start.get((pid, kind), 0)
        return {kind: round(seconds / wall, 2) for kind, seconds in sorted(by_kind.items(), key=lambda each: -each[1])}


def parse_size(text):
    width, height = text.lower().split("x")
    return {"width": int(width), "height": int(height)}


def command_check(arguments):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        if arguments.cdp:
            browser = playwright.chromium.connect_over_cdp(arguments.cdp)
            # evaluate in a tab it already has: a new tab in a headed browser can pull its window to the front
            pages = [page for context in browser.contexts for page in context.pages if page.url.startswith("http")]
            if not pages:
                print("browser_gpu: the browser has no open web page to check in; open one first", file=sys.stderr)
                return 2
            renderer = pages[0].evaluate(RENDERER_JS)
            print(f"renderer: {renderer}")
            print("hardware" if not is_software(renderer) else "SOFTWARE (WebGL on the CPU)")
            return 1 if is_software(renderer) else 0
        try:
            browser = launch(playwright)
        except SoftwareWebGL as error:
            print(error, file=sys.stderr)
            return 1
        print(f"renderer: {browser.gpu_renderer}")
        if arguments.url:
            page = browser.new_page()
            page.goto(arguments.url, timeout=CONFIG["page_load_timeout_ms"])
            print(f"in {arguments.url}: {page.evaluate(RENDERER_JS)}")
        browser.close()
        print("hardware")
        return 0


def preset_domain(context, url, domain, run_id):
    """dim-controller picks its zenoh domain from Desktop's /dimos-gateway/active; a plain `dimos run` needs it preset."""
    if domain is None:
        return
    if run_id is None:
        parts = urlsplit(url)
        try:
            with urllib.request.urlopen(f"{parts.scheme}://{parts.netloc}/dimos-gateway/active", timeout=5) as response:
                run_id = json.load(response).get("runId") or ""
        except Exception as error:
            print(f"browser_gpu: no run id from /dimos-gateway/active ({error!r}); pass --run-id", file=sys.stderr)
            run_id = ""
    context.add_init_script(f"localStorage.setItem('lv.runDomain', JSON.stringify({str(domain)!r})); localStorage.setItem('lv.runDomainRun', JSON.stringify({run_id!r}))")


def command_record(arguments):
    from playwright.sync_api import sync_playwright
    if arguments.nice:
        os.nice(arguments.nice)
    out = Path(arguments.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    size = parse_size(arguments.size)
    with sync_playwright() as playwright:
        try:
            browser = launch(playwright, args=["--hide-scrollbars"])
        except SoftwareWebGL as error:
            print(error, file=sys.stderr)
            return 1
        print(f"browser_gpu: WebGL renderer {browser.gpu_renderer}", flush=True)
        video_dir = out.parent / f".{out.stem}_video"
        context = browser.new_context(viewport=size, record_video_dir=str(video_dir), record_video_size=size)
        preset_domain(context, arguments.url, arguments.domain, arguments.run_id)
        # a separate, unrecorded context for re-checking the renderer: a GPU process crash falls back to SwiftShader
        watch_context = browser.new_context()
        page = context.new_page()
        page.goto(arguments.url, timeout=CONFIG["page_load_timeout_ms"])
        meter = CpuMeter()
        start = time.monotonic()
        shot = 0
        next_check = start + 30
        failure = None
        while time.monotonic() - start < arguments.seconds:
            page.wait_for_timeout(1000)
            meter.sample()
            if arguments.shot_every and time.monotonic() - start >= shot * arguments.shot_every:
                try:
                    page.screenshot(path=str(out.with_name(f"{out.stem}_shot_{shot:03d}.png")), timeout=CONFIG["screenshot_timeout_ms"])
                except Exception as error:
                    print(f"screenshot {shot} skipped: {error!r}"[:200], flush=True)
                shot += 1
            if time.monotonic() >= next_check:
                next_check += 30
                check_page = watch_context.new_page()
                renderer = check_page.evaluate(RENDERER_JS)
                check_page.close()
                if is_software(renderer):
                    failure = f"browser_gpu: the GPU was lost mid-recording, WebGL is now {renderer}; stopped"
                    break
        cores = meter.cores()
        context.close()
        page.video.save_as(str(out))
        page.video.delete()
        browser.close()
        try:
            video_dir.rmdir()
        except OSError:
            pass
    print(f"browser_gpu: CPU while recording (cores): {cores}")
    if failure:
        print(failure, file=sys.stderr)
        return 1
    print(out)
    return 0


def command_shot(arguments):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        try:
            browser = launch(playwright, args=["--hide-scrollbars"])
        except SoftwareWebGL as error:
            print(error, file=sys.stderr)
            return 1
        context = browser.new_context(viewport=parse_size(arguments.size))
        preset_domain(context, arguments.url, arguments.domain, arguments.run_id)
        page = context.new_page()
        page.goto(arguments.url, timeout=CONFIG["page_load_timeout_ms"])
        page.wait_for_timeout(arguments.wait * 1000)
        page.screenshot(path=arguments.out)
        browser.close()
    print(arguments.out)
    return 0


BENCH_PAGE = Path(__file__).with_name("browser_gpu_bench.html").read_text()


def command_bench(arguments):
    from playwright.sync_api import sync_playwright
    size = parse_size(arguments.size)
    with sync_playwright() as playwright:
        if arguments.flags == "gpu":
            browser = launch(playwright, allow_software=True)
        else:
            ubuntu_override()
            flags = {"old": OLD_FLAGS, "none": [], "alt": gpu_flag_sets()[-1]}[arguments.flags]
            browser = launch_installing(playwright, args=flags)
            browser.gpu_renderer = renderer_of(browser)
        video_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"browser_gpu_bench_{os.getpid()}"
        options = {} if arguments.no_record else {"record_video_dir": str(video_dir), "record_video_size": size}
        context = browser.new_context(viewport=size, **options)
        page = context.new_page()
        page.set_content(BENCH_PAGE.replace("POINTS_PER_SECOND", str(arguments.points_per_second)).replace("CAPACITY", str(arguments.capacity)))
        page.wait_for_timeout(3000)
        meter = CpuMeter()
        frames_before = page.evaluate("window.frames_drawn")
        end = time.monotonic() + arguments.seconds
        while time.monotonic() < end:
            page.wait_for_timeout(500)
            meter.sample()
        frames = page.evaluate("window.frames_drawn") - frames_before
        cores = meter.cores()
        context.close()
        if not arguments.no_record:
            page.video.delete()
        browser.close()
    result = {
        "flags": arguments.flags,
        "renderer": browser.gpu_renderer,
        "software": is_software(browser.gpu_renderer),
        "points_per_second": arguments.points_per_second,
        "points_drawn": arguments.capacity,
        "fps": round(frames / arguments.seconds, 1),
        "cpu_cores": cores,
        "cpu_cores_total": round(sum(cores.values()), 2),
        "recording": not arguments.no_record,
    }
    print(json.dumps(result))
    return 0


def patch_playwright():
    """Every chromium launch in this process gets the GPU flags and the software check."""
    from playwright.async_api import BrowserType as AsyncBrowserType
    from playwright.sync_api import BrowserType as SyncBrowserType
    ubuntu_override()

    def merged(kwargs, flags):
        return {**kwargs, "args": [*flags, *(kwargs.get("args") or [])]}

    original_launch = SyncBrowserType.launch
    original_persistent = SyncBrowserType.launch_persistent_context

    def sync_launch(self, *args, **kwargs):
        if self.name != "chromium":
            return original_launch(self, *args, **kwargs)
        renderer = None
        for flags in gpu_flag_sets():
            browser = original_launch(self, *args, **merged(kwargs, flags))
            renderer = renderer_of(browser)
            if not is_software(renderer):
                return browser
            browser.close()
        raise SoftwareWebGL(software_message(renderer, gpu_flag_sets()))

    def sync_persistent(self, user_data_dir, *args, **kwargs):
        if self.name != "chromium":
            return original_persistent(self, user_data_dir, *args, **kwargs)
        renderer = None
        for flags in gpu_flag_sets():
            context = original_persistent(self, user_data_dir, *args, **merged(kwargs, flags))
            renderer = renderer_of(context)
            if not is_software(renderer):
                return context
            context.close()
        raise SoftwareWebGL(software_message(renderer, gpu_flag_sets()))

    original_async_launch = AsyncBrowserType.launch

    async def async_launch(self, *args, **kwargs):
        if self.name != "chromium":
            return await original_async_launch(self, *args, **kwargs)
        renderer = None
        for flags in gpu_flag_sets():
            browser = await original_async_launch(self, *args, **merged(kwargs, flags))
            page = await browser.new_page()
            renderer = await page.evaluate(RENDERER_JS)
            await page.close()
            if not is_software(renderer):
                return browser
            await browser.close()
        raise SoftwareWebGL(software_message(renderer, gpu_flag_sets()))

    SyncBrowserType.launch = sync_launch
    SyncBrowserType.launch_persistent_context = sync_persistent
    AsyncBrowserType.launch = async_launch


def command_run(arguments):
    import runpy
    patch_playwright()
    sys.argv = [arguments.script, *arguments.script_args]
    sys.path.insert(0, str(Path(arguments.script).resolve().parent))
    runpy.run_path(arguments.script, run_name="__main__")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(prog="dtk browser_gpu", description=__doc__ + "\n\n" + USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="print the WebGL renderer; exit 1 when it is software")
    check.add_argument("url", nargs="?")
    check.add_argument("--cdp", help="check an already-running browser (e.g. chrome_agent's http://127.0.0.1:9222) instead")

    flags = commands.add_parser("flags", help="this platform's GPU launch flags")
    flags.add_argument("--json", action="store_true")

    record = commands.add_parser("record", help="record a page to a webm")
    record.add_argument("url", nargs="?", default="http://127.0.0.1:5555/apps/dim-controller/")
    record.add_argument("out")
    record.add_argument("--seconds", type=float, required=True)
    record.add_argument("--domain", help="zenoh run domain to preset (dim-controller's lv.runDomain), for a plain `dimos run`")
    record.add_argument("--run-id", help="the run that domain belongs to (default: Desktop's /dimos-gateway/active)")
    record.add_argument("--size", default="1600x900")
    record.add_argument("--shot-every", type=float, default=0, help="also a PNG every S seconds (0: none)")
    record.add_argument("--nice", type=int, default=10, help="niceness for the browser (default 10; 0 to leave it)")

    shot = commands.add_parser("shot", help="one screenshot")
    shot.add_argument("url")
    shot.add_argument("out")
    shot.add_argument("--wait", type=float, default=3)
    shot.add_argument("--size", default="1600x900")
    shot.add_argument("--domain")
    shot.add_argument("--run-id")

    bench = commands.add_parser("bench", help="WebGL point-cloud page: fps and the browser's CPU")
    bench.add_argument("--seconds", type=float, default=20)
    bench.add_argument("--points-per-second", type=int, default=250000)
    bench.add_argument("--capacity", type=int, default=500000, help="points kept and drawn every frame (the map); new ones overwrite the oldest")
    bench.add_argument("--flags", choices=["gpu", "alt", "old", "none"], default="gpu", help="gpu: browser_gpu.json (the first that is hardware); alt: its last flag set; old: the old capture scripts' flags; none: Playwright's default")
    bench.add_argument("--size", default="1600x900")
    bench.add_argument("--no-record", action="store_true", help="don't record video while measuring")

    run = commands.add_parser("run", help="run a Playwright python script with the GPU flags and check on every chromium launch")
    run.add_argument("script")
    run.add_argument("script_args", nargs=argparse.REMAINDER)

    arguments = parser.parse_args(argv)
    if arguments.command == "flags":
        if arguments.json:
            print(json.dumps(gpu_flag_sets()[0]))
        else:
            print(" ".join(gpu_flag_sets()[0]))
        return 0
    ubuntu_override()
    return {
        "check": command_check,
        "record": command_record,
        "shot": command_shot,
        "bench": command_bench,
        "run": command_run,
    }[arguments.command](arguments)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SoftwareWebGL as error:
        print(error, file=sys.stderr)
        sys.exit(1)

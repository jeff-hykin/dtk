"""The camera's night grade on a live recording2sim scene's look layer (usdcam 0.2's opt-in effects): haze, white
balance, exposure, auto exposure and bloom. Only these RenderSettings attributes change; the lamps, glowing heads, sky
override and every other look key are kept (night_look.py owns those).

    python look_grade.py SIM_LIVE OUT.usda [--haze D] [--exposure STOPS] [--auto-exposure 0|1] [--white TEMP TINT] [--bloom S T]
    scene_ws.py SIM_LIVE --agent ME put look OUT.usda

An option left out keeps the layer's value (or usdcam's default, off). autoExposure adapts over frames, so a single
offline still (sim2_camera_stills) does not show it; a streaming camera does.
"""

import argparse
from pathlib import Path

from night_look import settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_live", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, help="the look layer to edit (default: the live one)")
    parser.add_argument("--haze", type=float, help="usdcam volumetric: density of the haze the shadowed lamps light (0: none)")
    parser.add_argument("--exposure", type=float, help="stops added before the tone curve")
    parser.add_argument("--auto-exposure", type=int, choices=[0, 1], help="the camera adapts its exposure over frames")
    parser.add_argument("--white", type=float, nargs=2, metavar=("TEMP", "TINT"), help="white balance: + warmer, + magenta")
    parser.add_argument("--bloom", type=float, nargs=2, metavar=("STRENGTH", "THRESHOLD"))
    args = parser.parse_args()

    values = {}
    if args.haze is not None:
        values["dimos:look:volumetric"] = f"custom float dimos:look:volumetric = {args.haze:g}"
    if args.exposure is not None:
        values["dimos:look:exposure"] = f"custom float dimos:look:exposure = {args.exposure:g}"
    if args.auto_exposure is not None:
        values["dimos:look:autoExposure"] = f"custom bool dimos:look:autoExposure = {args.auto_exposure}"
    if args.white:
        values["dimos:look:temperature"] = f"custom float dimos:look:temperature = {args.white[0]:g}"
        values["dimos:look:tint"] = f"custom float dimos:look:tint = {args.white[1]:g}"
    if args.bloom:
        values["dimos:look:bloom"] = f"custom float dimos:look:bloom = {args.bloom[0]:g}"
        values["dimos:look:bloomThreshold"] = f"custom float dimos:look:bloomThreshold = {args.bloom[1]:g}"
    text = (args.base or args.sim_live / "live" / "layers" / "look.usda").read_text()
    args.out.write_text(settings(text, values))
    print(f"wrote {args.out}: {', '.join(k.split(':')[-1] for k in values) or 'nothing changed'}")

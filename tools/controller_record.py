#!/usr/bin/env python3
"""Record the dim-controller page (or any page) with headless Chromium on the GPU: `dtk browser_gpu record`, see `dtk browser_gpu --help`."""


import sys

import browser_gpu

USAGE = """
  dtk controller_record [URL] OUT.webm --seconds N [--domain D] [--run-id R] [--size 1600x900] [--shot-every S] [--nice 10]
  dtk controller_record --check [URL]      print the WebGL renderer; exit 1 when it is software
"""

if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[:1] == ["--check"]:
        arguments = ["check", *arguments[1:]]
    elif arguments[:1] in (["-h"], ["--help"]):
        print(__doc__ + USAGE)
        sys.exit(0)
    else:
        arguments = ["record", *arguments]
    try:
        sys.exit(browser_gpu.main(arguments))
    except browser_gpu.SoftwareWebGL as error:
        print(error, file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
"""Phase 30: download the screenshot reader (Tesseract.js, Apache-2.0; English model, MIT) into the web app.

    python3 tools/fetch_ocr.py            # writes python_reference/qre/web/static/vendor/ocr/

The app reads screenshots of holdings in the visitor's browser, so nothing is uploaded. That needs about 15 MB of
JavaScript, WebAssembly and a language model, too much to keep in git: this script fetches pinned versions from the
npm registry, checks each against the registry's published sha512 integrity hash, and unpacks only the files the
browser uses. The Docker build runs it; without it the app simply offers no screenshot button.
"""
import base64
import hashlib
import io
import os
import sys
import tarfile
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "python_reference", "qre", "web", "static", "vendor", "ocr")

# (tarball, integrity, {file in the package: where it goes under vendor/ocr})
PACKAGES = [
    ("https://registry.npmjs.org/tesseract.js/-/tesseract.js-7.0.0.tgz",
     "sha512-exPBkd+z+wM1BuMkx/Bjv43OeLBxhL5kKWsz/9JY+DXcXdiBjiAch0V49QR3oAJqCaL5qURE0vx9Eo+G5YE7mA==",
     {"package/dist/tesseract.min.js": "tesseract.min.js", "package/dist/worker.min.js": "worker.min.js",
      "package/LICENSE.md": "LICENSE-tesseract.js.txt"}),
    ("https://registry.npmjs.org/tesseract.js-core/-/tesseract.js-core-7.0.0.tgz",
     "sha512-WnNH518NzmbSq9zgTPeoF8c+xmilS8rFIl1YKbk/ptuuc7p6cLNELNuPAzcmsYw450ca6bLa8j3t0VAtq435Vw==",
     # the LSTM engine in its three builds; the browser loads the fastest one it supports
     {"package/tesseract-core-lstm.wasm.js": "tesseract-core-lstm.wasm.js",
      "package/tesseract-core-simd-lstm.wasm.js": "tesseract-core-simd-lstm.wasm.js",
      "package/tesseract-core-relaxedsimd-lstm.wasm.js": "tesseract-core-relaxedsimd-lstm.wasm.js",
      "package/LICENSE": "LICENSE-tesseract.js-core.txt"}),
    ("https://registry.npmjs.org/@tesseract.js-data/eng/-/eng-1.0.0.tgz",
     "sha512-mbTumm6KQPUHyzTPQaF3ObXYnx0SqqfV2nabqFVQBwD6Kl7PhGSLSzOlfFTWy0P3BjghaSKA2W9GB19Jk+ZcTg==",
     {"package/4.0.0_best_int/eng.traineddata.gz": "lang/eng.traineddata.gz"}),
]


def fetch(url, integrity):
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    algo, want = integrity.split("-", 1)
    got = base64.b64encode(hashlib.new(algo, blob).digest()).decode()
    if got != want:
        raise SystemExit(f"integrity check failed for {url}: expected {want}, got {got}")
    return blob


def main():
    os.makedirs(os.path.join(OUT, "lang"), exist_ok=True)
    total = 0
    for url, integrity, files in PACKAGES:
        blob = fetch(url, integrity)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            names = set(tar.getnames())
            for src, dst in files.items():
                if src not in names:
                    if src.endswith(("LICENSE", "LICENSE.md")):
                        continue                         # licence file names vary between releases
                    raise SystemExit(f"{src} is missing from {url}")
                data = tar.extractfile(src).read()
                with open(os.path.join(OUT, dst), "wb") as f:
                    f.write(data)
                total += len(data)
    print(f"screenshot reader installed in {os.path.relpath(OUT, ROOT)} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())

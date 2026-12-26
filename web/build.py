"""Build a single network-independent dashboard, including type and icons."""

import argparse
import json
from base64 import b64encode
from pathlib import Path

web = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=Path("results"))
args = parser.parse_args()


def read(name):
    return (web / name).read_text()


bundle = {
    name: json.loads((args.results / (name + ".json")).read_text())
    for name in ("metrics", "trials", "grid", "scenarios", "run")
}
bundle["icons"] = json.loads(read("icons.json"))
config = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace(
    "</", "<\\/"
)
font = b64encode((web / "geist.woff2").read_bytes()).decode()
html = (
    read("index.html")
    .replace("/*CSS*/", read("style.css").replace("FONT_SOURCE", font))
    .replace("/*DATA*/", config)
    .replace("/*APP*/", read("app.js"))
)
licenses = "\n".join(read(f + "-LICENSE.txt") for f in ["Geist", "Lucide"])
site = Path("site")
site.mkdir(exist_ok=True)
(site / "index.html").write_text(
    html + "\n<!-- Third party notices\n" + licenses + "\n-->\n"
)
print("Built", site / "index.html")

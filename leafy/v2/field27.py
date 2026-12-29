"""Screen the new field images and extend the frozen V2.4 replay."""
import shutil
from leafy.v2.download27 import ROOT, OUT
from leafy.v2.field23 import screen
from leafy.v2.pack24 import pack


def main():
    cache = ROOT / "fingerprints.json"
    if not cache.exists():
        shutil.copyfile("artifacts/v24/fingerprints.json", cache)
    screen(ROOT, OUT, ("healthy", "rust", "scab"), ("v23", "v24", "v24/negative"))
    pack("27")


if __name__ == "__main__":
    main()

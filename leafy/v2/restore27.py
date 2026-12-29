"""Rebuild the V2.7 notebook inputs from pinned images and the local V2.4 ZIP."""
from leafy.cornell import records
from leafy.v2.download27 import ROOT, OUT
from leafy.v2.pack24 import pack
from leafy.v2.restore22 import restore_field

if __name__ == "__main__":
    restore_field(records(OUT / "field.csv"), ROOT)
    pack("27")

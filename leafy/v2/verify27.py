"""Check the V2.7 notebook output against the local replay."""
from leafy.v2.download27 import ROOT, OUT
from leafy.v2.verify24 import main

if __name__ == "__main__":
    main(ROOT, OUT, "2.7")

"""Recover pinned additions without reselecting images."""
from leafy.cornell import records
from leafy.v2.field24 import ROOT, OUT
from leafy.v2.restore22 import restore_field

if __name__=="__main__":
    restore_field(records(OUT/"field.csv")+records(OUT/"negative/field.csv"),ROOT)

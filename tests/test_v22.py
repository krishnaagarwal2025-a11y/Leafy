import unittest
from leafy.v2.tune22 import checked_rows
from leafy.v2.field22 import OUT, BASE, records
from leafy import LABELS


class TestField22(unittest.TestCase):
    def test_block_test_and_duplicates(self):
        row = dict(file='a.jpg',label='healthy',split='train',source='field')
        for invalid in [[row,row],[dict(row,split='test')],[dict(row,label='unknown')]]:
            with self.assertRaises(ValueError):
                checked_rows(invalid,LABELS)

    def test_frozen_replay(self):
        manifest = checked_rows(records(OUT/'replay.csv'),LABELS)
        ref = {r['blob_sha']+'.jpg':r for r in records(BASE)}
        field = {r['sha256']+'.jpg':r for r in records(OUT/'field.csv')}
        for r in manifest:
            if r['source']=='v2':
                orig = ref[r['file']]
                self.assertEqual(orig['split_v2'],r['split'])
            else:
                orig = field[r['file']]
                self.assertGreater(int(orig['min_distance']),6)
                self.assertEqual(orig['split'],r['split'])
            self.assertEqual(orig['label'],r['label'])
        self.assertEqual({r['file'] for r in manifest if r['source']=='field'},set(field))
        self.assertEqual(sum(r['source']=='v2' and r['split']=='validation' for r in manifest),812)

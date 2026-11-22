"""Synthetic byte fixtures exercise data recovery, never experimental model output."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE=Path(__file__).resolve().parents[1]/'cluster/recover_scow_upload_20261102.py'
spec=importlib.util.spec_from_file_location('recover_scow_upload',MODULE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def stage(root,data,chunk_size=3):
    source=root/'chunks';source.mkdir()
    for index,offset in enumerate(range(0,len(data),chunk_size),1):
        block=data[offset:offset+chunk_size]
        (source/(hashlib.sha256(block).hexdigest()+'_'+str(index)+'.scowuploadtemp')).write_bytes(block)
    return source


class RecoveryTests(unittest.TestCase):
    def test_valid_recovery_numeric_order_and_sources_retained(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=bytes(range(35));source=stage(root,data)
            before={p.name:p.read_bytes() for p in source.iterdir()};target=root/'archive.zip'
            report=m.recover(source,target,len(data),3,hashlib.sha256(data).hexdigest())
            self.assertEqual(target.read_bytes(),data);self.assertEqual(report['parts_verified'],12)
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})

    def test_missing_part_stops_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=stage(root,b'abcdefghi');next(source.glob('*_2.scowuploadtemp')).unlink()
            target=root/'archive.zip'
            with self.assertRaises(ValueError):m.recover(source,target,9,3,'0'*64)
            self.assertFalse(target.exists());self.assertFalse((root/'.archive.zip.recovering_20261102').exists())

    def test_duplicate_index_and_wrong_length_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            source=stage(Path(d),b'abcdefgh')
            (source/('0'*64+'_1.scowuploadtemp')).write_bytes(b'bad')
            info,_=m.inventory(source,8,3)
            self.assertFalse(info['metadata_ready']);self.assertEqual(info['duplicate_indices'],[1])

    def test_chunk_sha_mismatch_retains_partial_without_final(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=stage(root,b'abcdef')
            next(source.glob('*_2.scowuploadtemp')).write_bytes(b'xyz')
            target=root/'archive.zip'
            with self.assertRaisesRegex(ValueError,'Chunk identity/SHA'):m.recover(source,target,6,3,hashlib.sha256(b'abcdef').hexdigest())
            self.assertFalse(target.exists());self.assertTrue((root/'.archive.zip.recovering_20261102').exists())

    def test_complete_hash_mismatch_never_finalizes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=stage(root,b'abcdef');target=root/'archive.zip'
            with self.assertRaisesRegex(ValueError,'Full archive'):m.recover(source,target,6,3,'0'*64)
            self.assertFalse(target.exists())

    def test_existing_unrelated_target_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=stage(root,b'abcdef');target=root/'archive.zip';target.write_bytes(b'user-file')
            with self.assertRaisesRegex(ValueError,'Destination already exists'):m.recover(source,target,6,3,'0'*64)
            self.assertEqual(target.read_bytes(),b'user-file')

    def test_existing_valid_target_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=b'abcdef';source=stage(root,data);target=root/'archive.zip';target.write_bytes(data)
            result=m.recover(source,target,6,3,hashlib.sha256(data).hexdigest())
            self.assertEqual(result['status'],'already_verified')

    def test_exclusive_submission_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            receipt=Path(d)/'receipt.json';m.save_exclusive(receipt,{'job':'first'})
            before=receipt.read_bytes()
            with self.assertRaises(FileExistsError):m.save_exclusive(receipt,{'job':'second'})
            self.assertEqual(receipt.read_bytes(),before)


if __name__=='__main__':unittest.main()

"""Run local regression checks and verify protected historical artifact hashes."""
from __future__ import annotations
import argparse
import time
import tempfile
import unittest
from pathlib import Path
from .io import ROOT,load,dump,sha256,stamp


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'review'):raise ValueError('Output must be in review')
    out.mkdir(parents=True,exist_ok=False)
    protected={**load(ROOT/'review/week2_20261025/protected_before.sha256.json'),
               **load(ROOT/'review/week2_20261025/acceptance.lock.json')['files']}
    before_errors=[name for name,digest in protected.items() if not (ROOT/name).is_file() or sha256(ROOT/name)!=digest]
    if before_errors:raise ValueError('Previously protected input changed: '+str(before_errors))
    # Existing gating_analysis tests regenerate this deterministic diagnostic but
    # include the current timestamp. Restore the exact historical bytes, explicitly.
    fixture=ROOT/'runs/gating_v1/geometry_control_v1/diagnostics_v1.json'
    fixture_bytes=fixture.read_bytes();start=time.monotonic()
    temp_root=out/'temporary_test_files';temp_root.mkdir()
    original_temp=tempfile.tempdir;tempfile.tempdir=str(temp_root)
    try:
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
        with (out/'tests.log').open('w',encoding='utf8') as stream:
            result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    finally:
        fixture.write_bytes(fixture_bytes)
        tempfile.tempdir=original_temp
    changed=[name for name,digest in protected.items() if sha256(ROOT/name)!=digest]
    record={'created_at_utc':stamp(),'success':result.wasSuccessful() and not changed,
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
        'elapsed_seconds':time.monotonic()-start,'protected_files_verified':len(protected),'protected_files_changed':changed,
        'timestamp_fixture_restored_exactly':sha256(fixture),
        'tested_sources_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for folder in ('tests','conformation_grounding') for p in sorted((ROOT/folder).glob('*.py'))},
        'model_runs':0}
    dump(out/'tests.json',record);print({k:v for k,v in record.items() if k!='tested_sources_sha256'})
    if not record['success']:raise SystemExit(1)


if __name__=='__main__':main()

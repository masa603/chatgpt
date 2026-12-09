"""Refresh the portable Arduino ZIP and hashes; never synthesize measurement results."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build():
    folder=ROOT/'ram_probe_v11'
    (ROOT/'downloads').mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'downloads/ram_probe_v11.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['ram_probe_v11.ino','ram_model_v11.h','conditions.json','run_ram_builds.py','elf_ram.py','README.md']:
            item=zipfile.ZipInfo('ram_probe_v11/'+name,date_time=(2026,12,4,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED;item.external_attr=0o644<<16
            archive.writestr(item,(folder/name).read_bytes())
    paths=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and 'compile_results' not in p.parts and p.name!='manifest.json')
    additional_path=ROOT/'h50/target_build_summary.json'
    additional=json.loads(additional_path.read_text()) if additional_path.exists() else None
    h60_path=ROOT/'target_builds/h60/summary.json'
    h60=json.loads(h60_path.read_text()) if h60_path.exists() else None
    all_builds_path=ROOT/'target_builds/full8/summary.json'
    all_builds=json.loads(all_builds_path.read_text()) if all_builds_path.exists() else None
    physical_path=ROOT/'device_measurements/summary.json'
    physical=json.loads(physical_path.read_text()) if physical_path.exists() else None
    measured=physical['completed_conditions'] if physical else []
    report_path=ROOT/'report/verification.json'
    report=json.loads(report_path.read_text()) if report_path.exists() else None
    dates=['2026-12-04']
    if physical:dates.append(physical['latest_date_received_japan'])
    if report:dates.append(report['date_japan'])
    record={'date_japan':max(dates),
        'device_logs_latest_received_date_japan':physical['latest_date_received_japan'] if physical else None,
        'scope':'All8 target builds and additional H50 verified;received device logs listed separately' if measured else 'All8 target builds and additional H50 verified;physical execution and timing pending',
        'target_build_records_date_japan':'2026-12-04',
        'received_device_timing_conditions':measured,
        'device_timing_summary_path':'device_measurements/summary.json' if physical else None,
        'verified_all8_target_builds':[{k:c[k] for k in ['H','format','status','physical_execution']} for c in all_builds['conditions']] if all_builds else [],
        'verified_H60_target_builds':[{k:c[k] for k in ['H','format','status','physical_execution']} for c in h60['conditions']] if h60 else [],
        'additional_H50_target_compile':additional['Arduino_target_compile'] if additional else None,
        'additional_H50_physical_execution':'PASS_RECEIVED_DEVICE_LOG' if any(c['H']==50 and c['format']=='DENSE' for c in measured) else (additional['Arduino_execution_status'] if additional else None),
        'files':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,
                  'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
    (ROOT/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'Packaged Arduino ZIP and {len(paths)} file hashes;device timing received for {len(measured)} conditions.')


if __name__=='__main__':build()

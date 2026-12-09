"""Package unchanged models for the remaining local checks; create no measurements."""

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'local_checks'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(path, files):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as stream:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 9, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            stream.writestr(info, data)
    with zipfile.ZipFile(path) as stream:
        assert stream.testzip() is None


def build():
    OUT.mkdir(exist_ok=True)
    base = (ROOT / 'ram_probe_v11/ram_probe_v11.ino').read_bytes()
    header = (ROOT / 'ram_probe_v11/ram_model_v11.h').read_bytes()
    verified = json.loads((ROOT / 'target_builds/full8/summary.json').read_text())
    assert sha(base) == verified['source_sketch_sha256']
    assert sha(header) == verified['source_header_sha256']
    builds = {(r['H'], r['format']): r for r in verified['conditions']}
    physical = json.loads((ROOT / 'device_measurements/summary.json').read_text())
    measured = {(r['H'], r['format']) for r in physical['completed_conditions']}
    all_files, remaining_files, rows = {}, {}, []

    for hidden, sparse in [(40, 0), (40, 1), (60, 1), (80, 1), (100, 1),
                          (50, 0), (60, 0), (80, 0), (100, 0)]:
        fmt = 'CSR' if sparse else 'DENSE'
        name = f'h{hidden}_{fmt.lower()}'
        if hidden == 50:
            folder = ROOT / 'h50/h50_dense'
            source = (folder / 'h50_dense.ino').read_bytes()
            parameters = (folder / 'h50_parameters.h').read_bytes()
            meta = json.loads((folder / 'model_metadata.json').read_text())
            assert sha(source) == meta['firmware_sha256']
            assert sha(parameters) == meta['header_sha256']
            files = {f'{name}/{name}.ino': source,
                     f'{name}/h50_parameters.h': parameters}
            target_status = json.loads((ROOT / 'h50/target_build_summary.json').read_text())['Arduino_target_compile']
            already_measured = (hidden, fmt) in measured
            role = 'ADDITIONAL_H50_SEPARATE_TRAINING'
        else:
            text = base.decode().replace('#define RAM_H 40\n', f'#define RAM_H {hidden}\n', 1)
            text = text.replace('#define RAM_CSR 0 ', f'#define RAM_CSR {sparse} ', 1)
            normalized = re.sub(r'(?m)^#define RAM_H \d+$', '#define RAM_H 40', text)
            normalized = re.sub(r'(?m)^#define RAM_CSR [01] ', '#define RAM_CSR 0 ', normalized)
            assert normalized.encode() == base, 'Only the two configuration macros may differ.'
            source = text.encode()
            files = {f'{name}/{name}.ino': source, f'{name}/ram_model_v11.h': header}
            target_status = builds[hidden, fmt]['status']
            already_measured = (hidden, fmt) in measured
            role = 'FROZEN_V10_UNCHANGED'
        archive(OUT / (name + '.zip'), files)
        all_files.update(files)
        pending_execution = not already_measured and target_status == 'PASS'
        if pending_execution:
            remaining_files.update(files)
        rows.append({'H': hidden, 'format': fmt, 'archive': name + '.zip',
                     'role': role, 'cloud_build_status': target_status,
                     'physical_timing_log_received': already_measured,
                     'local_IDE_memory_lines_received': False,
                     'pending_execution': pending_execution,
                     'sketch_sha256': sha(source),
                     'files': {n: sha(d) for n, d in files.items()}})

    expected_pending={(60, 'CSR'), (80, 'CSR'), (100, 'CSR'), (50, 'DENSE')}-measured
    assert {(r['H'], r['format']) for r in rows if r['pending_execution']} == expected_pending
    metadata = {'prepared_date_japan': '2026-12-09',
                'role': 'LOCAL_CHECK_PREPARATION_ONLY;NO_NEW_RESULTS',
                'physical_status_source': '../device_measurements/summary.json',
                'physical_status_source_sha256': sha((ROOT / 'device_measurements/summary.json').read_bytes()),
                'cloud_build_compiler': 'GCC7.3.1;LOCAL_IDE_MAY_DIFFER',
                'new_sensor_capture': False, 'new_timing_measurement': False,
                'peak_stack_measurement_implemented': False,
                'retraining': False, 'threshold_changes': False, 'conditions': rows}
    encoded = (json.dumps(metadata, ensure_ascii=False, indent=2) + '\n').encode()
    (OUT / 'bundle_metadata.json').write_bytes(encoded)
    fields = ['H', 'format', 'cloud_build_status', 'physical_timing_log_received',
              'local_IDE_memory_lines_received', 'pending_execution', 'archive']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: r[k] for k in fields} for r in rows)
    checklist = buffer.getvalue().encode()
    (OUT / 'checklist.csv').write_bytes(checklist)
    common = {'README.md': (OUT / 'README.md').read_bytes(),
              'checklist.csv': checklist, 'bundle_metadata.json': encoded}
    speed_guide = OUT / 'SPEED_ONLY.md'
    if speed_guide.exists():
        common['SPEED_ONLY.md'] = speed_guide.read_bytes()
    archive(OUT / 'remaining_runs.zip', {**remaining_files, **common})
    archive(OUT / 'all_local_checks.zip', {**all_files, **common})
    print(f'Prepared 9 preset sketches, {len(expected_pending)} pending execution conditions, and compile-check instructions; no new measurements.')


if __name__ == '__main__':
    build()

"""Package final PDFs and separate code/data archives from verified experiment records."""

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

from device_results import load_device_results

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
OUT = ROOT / 'final_delivery'
PREFIXES = ('ram_experiment_v11/', 'experiment_report_v10/', 'archive/teacher_result_v10/',
            'archive/pruning/', 'archive/retraining/', 'archive/calibration_retraining/',
            'archive/distributed_training/')
SOURCE_SUFFIXES = {'.py', '.ino', '.h', '.hpp', '.c', '.cpp', '.lua', '.tex', '.md', '.ipynb'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_zip(path, files):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            assert not name.startswith('/') and '..' not in Path(name).parts
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data, compresslevel=9)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None


def build():
    summary, runs, pairs = load_device_results(HERE)
    assert set(runs) == {(40,'DENSE'), (40,'CSR'), (50,'DENSE'), (60,'CSR'), (80,'CSR'), (100,'CSR')}
    assert len(pairs) == 1 and pairs[0]['H'] == 40
    verified = json.loads((HERE / 'report/verification.json').read_text())
    assert verified['prepared_build_successful_conditions_timed'] and verified['physical_colour_mse_count'] == 80
    assert verified['additional_H50_physical_execution'] == 'PASS_RECEIVED_DEVICE_LOG'
    oral = json.loads((HERE / 'explanation/oral_verification.json').read_text())
    assert oral['source_report_pdf_sha256'] == digest((HERE / 'report/report.pdf').read_bytes())
    upstream = json.loads((HERE / 'manifest.json').read_text())
    for entry in upstream['files']:
        content = (HERE / entry['path']).read_bytes()
        assert len(content) == entry['bytes'] and digest(content) == entry['sha256'], entry['path']

    OUT.mkdir(exist_ok=True)
    for name, source in {'report.pdf': 'report/report.pdf', 'report.docx': 'report/report.docx',
                         'oral_guide.pdf': 'explanation/oral_guide.pdf'}.items():
        (OUT / name).write_bytes((HERE / source).read_bytes())
    readme = (OUT / 'README.md').read_bytes()
    timing = []
    for (hidden, fmt), run in sorted(runs.items()):
        timing.append({'H': hidden, 'format': fmt,
                       'role': 'ADDITIONAL_FRESH_INITIALIZATION' if hidden == 50 else 'PRIMARY',
                       'mean_us_per_inference': f"{run['mean_us_per_inference']:.3f}",
                       'sample_sd_of_5_group_means_us': f"{run['sample_sd_of_group_means_us']:.4f}",
                       'groups': 5, 'calls_per_group': 100,
                       'source': 'ram_experiment_v11/device_measurements/' + run['record_directory'],
                       'source_log_sha256': run['original_log_sha256']})
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, list(timing[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(timing)
    (OUT / 'timing_summary.csv').write_text(output.getvalue())
    (OUT / 'mse_summary.csv').write_bytes((ROOT / 'experiment_report_v10/data/physical10_mse_summary.csv').read_bytes())

    notes = {'README.md', 'archive/moved_paths.json', 'final_delivery/README.md', 'final_delivery/requirements_check.md'}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    names = {name for name in tracked if name and (name.startswith(PREFIXES) or name in notes)}
    names.add(str(Path(__file__).resolve().relative_to(ROOT)))
    omitted = {name for name in names if name.endswith('.zip') and name.startswith((
        'ram_experiment_v11/local_checks/', 'ram_experiment_v11/local_timing/',
        'ram_experiment_v11/downloads/', 'ram_experiment_v11/h50/downloads/'))}
    omitted.update(name for name in names if name.startswith('archive/')
                   and Path(name).suffix not in {'.py','.lua','.md'}
                   and name != 'archive/moved_paths.json')
    omitted.update(name for name in names if name.startswith('ram_experiment_v11/')
                   and (Path(name).suffix in {'.elf','.bin','.hex'}
                        or name.endswith('/artifacts.zip')))
    omitted.update({'ram_experiment_v11/report/report.pdf',
                    'ram_experiment_v11/report/report.docx',
                    'ram_experiment_v11/explanation/oral_guide.pdf'})
    project = {name: (ROOT / name).read_bytes() for name in sorted(names - omitted)}
    portable = dict(upstream)
    portable['files'] = [entry for entry in upstream['files'] if 'ram_experiment_v11/' + entry['path'] in project]
    portable['portable_selection'] = True
    portable['upstream_manifest_sha256'] = digest((HERE / 'manifest.json').read_bytes())
    portable['omitted_from_portable_selection'] = sorted(omitted)
    project['ram_experiment_v11/manifest.json'] = (json.dumps(portable, ensure_ascii=False, indent=2) + '\n').encode()
    h50_name = 'ram_experiment_v11/h50/manifest.json'
    h50_manifest = json.loads(project[h50_name])
    h50_manifest['files'] = [e for e in h50_manifest['files']
                             if 'ram_experiment_v11/h50/' + e['path'] in project]
    h50_manifest['portable_selection'] = True
    h50_manifest['upstream_manifest_sha256'] = digest((ROOT / h50_name).read_bytes())
    project[h50_name] = (json.dumps(h50_manifest, ensure_ascii=False, indent=2) + '\n').encode()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    inventory = {'date_japan': verified['date_japan'], 'source_commit': commit,
                 'scope': 'UNCHANGED_SOURCE_AND_SCIENTIFIC_RECORDS;PORTABLE_MANIFEST_ADAPTED_TO_SELECTED_FILES',
                 'files': [{'path': name, 'bytes': len(data), 'sha256': digest(data)} for name, data in sorted(project.items())]}
    code, data = {}, {}
    for name, content in project.items():
        path = Path(name)
        source = path.suffix in SOURCE_SUFFIXES or path.name.startswith('requirements') and path.suffix == '.txt'
        (code if source else data)['project/' + name] = content
    code['project/SNAPSHOT_MANIFEST.json'] = (json.dumps(inventory, ensure_ascii=False, indent=2) + '\n').encode()
    code['README.md'] = data['README.md'] = readme
    data['learning_data/training135.csv'] = (ROOT / 'experiment_report_v10/data/training135.csv').read_bytes()
    assert data['learning_data/training135.csv'] == (HERE / 'h50/training135.csv').read_bytes()
    for hidden, fmt in [(40,'dense'), (40,'csr'), (50,'dense'), (60,'csr'), (80,'csr'), (100,'csr'),
                        (60,'dense'), (80,'dense'), (100,'dense')]:
        group = 'additional' if hidden == 50 else 'measured' if (hidden,fmt.upper()) in runs else 'build_checks'
        with zipfile.ZipFile(HERE / f'local_checks/h{hidden}_{fmt}.zip') as archive:
            for name in archive.namelist():
                code['arduino/' + group + '/' + name] = archive.read(name)
    for path in (ROOT / 'experiment_report_v10/code/teacher_fresh_v10').iterdir():
        if path.is_file(): code['arduino/colour_capture/teacher_fresh_v10/' + path.name] = path.read_bytes()
    write_zip(OUT / 'code.zip', code)
    write_zip(OUT / 'data.zip', data)
    contents = {p.name: p.read_bytes() for p in sorted(OUT.iterdir())
                if p.is_file() and p.name not in ['manifest.json', 'submission_bundle.zip']}
    checksums = {'date_japan': verified['date_japan'], 'source_commit': commit,
                 'files': [{'path': name, 'bytes': len(content), 'sha256': digest(content)}
                           for name, content in sorted(contents.items())]}
    contents['checksums.json'] = (json.dumps(checksums, ensure_ascii=False, indent=2) + '\n').encode()
    write_zip(OUT / 'submission_bundle.zip', contents)
    checksums['project_files'] = len(project)
    checksums['omitted_from_portable_selection'] = sorted(omitted)
    checksums['files'].append({'path': 'submission_bundle.zip', 'bytes': (OUT / 'submission_bundle.zip').stat().st_size,
                              'sha256': digest((OUT / 'submission_bundle.zip').read_bytes())})
    (OUT / 'manifest.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'project_files': len(project), 'timed_conditions': len(runs),
                      'archives_MiB': {name: round((OUT / name).stat().st_size / 2**20, 2)
                                      for name in ['code.zip', 'data.zip', 'submission_bundle.zip']}}, ensure_ascii=False))


if __name__ == '__main__':
    build()

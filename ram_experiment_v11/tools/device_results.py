"""Read verified physical runs without substituting host or historical timings."""

import csv
import hashlib
import json
from pathlib import Path
import statistics


def timing_condition_text(runs):
    labels=[]
    for hidden in sorted({h for h, _ in runs}):
        formats=[name for fmt,name in [('DENSE','Dense'),('CSR','CSR')] if (hidden,fmt) in runs]
        labels.append(f"H{hidden} "+'・'.join(formats))
    return '，'.join(labels)


def timing_table_rows(runs, pairs, include_sd=True):
    paired={p['H']:p for p in pairs}
    lines=[]
    for hidden in sorted({h for h, _ in runs}):
        cells=[]
        for fmt in ['DENSE','CSR']:
            run=runs.get((hidden,fmt))
            if run is None:
                cells.append('—')
                continue
            cell=f"{run['mean_us_per_inference']:.3f}"
            if include_sd:cell+=f" ± {run['sample_sd_of_group_means_us']:.4f}"
            cells.append(cell)
        reduction=f"{paired[hidden]['time_reduction_percent']:.2f}%" if hidden in paired else '—'
        lines.append(f"| {hidden} | {cells[0]} | {cells[1]} | {reduction} |")
    return '\n'.join(lines)


def unpaired_timing_note(runs, pairs):
    paired={p['H'] for p in pairs}
    notes=[]
    for (hidden,fmt),run in sorted(runs.items()):
        if hidden in paired:continue
        label='Dense' if fmt=='DENSE' else 'CSR'
        notes.append(f"H{hidden} {label}は平均{run['mean_us_per_inference']:.3f} µs，標本SD{run['sample_sd_of_group_means_us']:.4f} µs")
    if not notes:return ''
    return '単独計測では，'+'，'.join(notes)+'となった．同じHの両方式がそろっていないため，短縮率は算出していない．'


def load_device_results(root):
    root = Path(root)
    folder = root / 'device_measurements'
    summary = json.loads((folder / 'summary.json').read_text())
    latest = {}
    for item in summary['completed_conditions']:
        run = folder / item['record_directory']
        result = json.loads((run / 'verification.json').read_text())
        assert result['original_log_sha256'] == hashlib.sha256((run / 'submitted_log.txt').read_bytes()).hexdigest()
        sketch = root / result.get('host_sketch_path','ram_probe_v11/ram_probe_v11.ino')
        header = root / result.get('model_header_path','ram_probe_v11/ram_model_v11.h')
        assert result['host_sketch_source_sha256'] == hashlib.sha256(sketch.read_bytes()).hexdigest()
        assert result['model_header_sha256'] == hashlib.sha256(header.read_bytes()).hexdigest()
        assert result['RAM_address_check'] == result['RGB8_match_frozen_model'] == 'PASS'
        with (run / 'timing_groups.csv').open() as stream:
            groups = list(csv.DictReader(stream))
        assert len(groups) == result['groups'] == 5
        rates = [int(r['total_us']) / result['calls_per_group'] for r in groups]
        assert abs(statistics.mean(rates) - result['mean_us_per_inference']) < 1e-9
        assert abs(statistics.stdev(rates) - result['sample_sd_of_group_means_us']) < 1e-9
        result['record_directory'] = item['record_directory']
        latest[result['H'], result['format']] = result
    assert (40, 'DENSE') in latest and (40, 'CSR') in latest
    pairs = []
    equal = ['compiler', 'f_cpu_hz', 'model_source_sha256', 'input_file_sha256',
             'timing_scope', 'warmup_calls', 'groups', 'calls_per_group']
    for h in sorted({key[0] for key in latest}):
        dense, csr = latest.get((h, 'DENSE')), latest.get((h, 'CSR'))
        if dense and csr and all(dense[k] == csr[k] for k in equal):
            pairs.append({'H': h, 'dense_mean_us': dense['mean_us_per_inference'],
                          'csr_mean_us': csr['mean_us_per_inference'],
                          'time_reduction_percent': 100 * (1 - csr['mean_us_per_inference'] / dense['mean_us_per_inference'])})
    assert any(p['H'] == 40 for p in pairs)
    return summary, latest, pairs

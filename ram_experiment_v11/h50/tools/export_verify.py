"""Export H50 mutable arrays and independently test the actual sketch on a host."""

import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OLD=ROOT/'experiment_report_v10'
sys.path[:0]=[str(ROOT/'archive/pruning'),str(HERE.parent/'tools')]
from export_csr_arduino import array_definition,dense_layer_references
from verify_host import STUB,RUNNER


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def execute(command,**kwargs):
    result=subprocess.run(command,capture_output=True,text=True,**kwargs)
    if result.returncode:raise RuntimeError(f'{command}\n{result.stderr}')
    return result.stdout


def main():
    packed=np.load(HERE/'model/model_arrays.npz',allow_pickle=False)
    layers=[(packed[f'weight_{i}'],packed[f'bias_{i}']) for i in (1,2,3)]
    folder=HERE/'h50_dense';folder.mkdir(exist_ok=True)
    original=HERE.parent/'ram_probe_v11/ram_probe_v11.ino'
    sketch=original.read_text().replace('#define RAM_H 40','#define RAM_H 50')
    sketch=sketch.replace('ram_model_v11.h','h50_parameters.h').replace('RAM_PROBE_V11','H50_DENSE')
    sketch=sketch.replace('FROZEN_V10_MODEL_SOURCE_SHA256','MODEL_SOURCE_SHA256')
    sketch=sketch.replace('// Change these two settings and Verify one condition at a time.',
        '// Dedicated H50 Dense model. Archived-input replay and timing commands.')
    (folder/'h50_dense.ino').write_text(sketch)
    header='''#pragma once
#include <stdint.h>
#include <stddef.h>
#if RAM_H != 50 || RAM_CSR != 0
#error "This header contains only H50 Dense."
#endif
#if defined(__GNUC__)
#define RAM_ARRAY __attribute__((used,section(".data.ram_model")))
#else
#error "GNU-compatible compiler required."
#endif
#define RAM_THRESHOLD (0.0)
namespace ram_model {
struct DenseModel {int hidden;float *w1,*b1,*w2,*b2,*w3,*b3;};
'''
    arrays=[]
    for i,(weight,bias) in enumerate(layers,1):
        for name,values in [(f'weight_{i}',weight.reshape(-1)),(f'bias_{i}',bias)]:
            definition=array_definition(name,values,'float').replace('const ','')
            header+=definition.replace(' = {',' RAM_ARRAY = {')
            arrays.append({'name':name,'bytes':values.nbytes})
    assert sum(a['bytes'] for a in arrays)==11612
    header+='enum {MODEL_ARRAY_BYTES=11612};\n'
    header+='char MODEL_SOURCE_SHA256[]="'+sha(HERE/'model/model_arrays.npz')+'";\n'
    header+='DenseModel MODEL={50,weight_1,bias_1,weight_2,bias_2,weight_3,bias_3};\n}\n'
    rows=read(OLD/'data/old_saved_input9.csv')
    inputs=np.array([[r[f'input_{c}'] for c in 'rgb'] for r in rows],np.float32)
    target=np.array([[r[f'target_{c}8'] for c in 'rgb'] for r in rows],np.uint8)
    expected=np.floor(np.clip(dense_layer_references(layers,inputs)[-1].astype(float),0,1)*255+.5).astype(np.uint8)
    header+='namespace ram_fixture {\n'
    for name,values,kind in [('inputs',inputs,'float'),('target',target,'uint8_t'),('expected',expected,'uint8_t')]:
        header+=array_definition(name,values,kind).replace('const ','')
    header+='}\n'
    assert not re.search(r'\bconst\b|\bconstexpr\b',header+sketch)
    (folder/'h50_parameters.h').write_text(header)
    metadata={'H':50,'format':'DENSE','network':'3-50-50-3','arrays':arrays,
        'model_array_bytes':11612,'fixture_bytes':162,'declared_work_array_bytes':800,
        'model_arrays_sha256':sha(HERE/'model/model_arrays.npz'),
        'firmware_sha256':sha(folder/'h50_dense.ino'),'header_sha256':sha(folder/'h50_parameters.h')}
    (folder/'model_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    records=[]
    paths=[OLD/'data'/n for n in ['training135.csv','old_saved_input9.csv','threshold_validation128.csv']]
    paths+=sorted((OLD/'source_snapshot/teacher_result_v10/fresh_readings').glob('capture_*/inputs.csv'))
    for path in paths:records+=read(path)
    cases=np.concatenate([np.array([[r[f'input_{c}'] for c in 'rgb'] for r in records],np.float32),
        np.random.default_rng(42).random((256,3),dtype=np.float32),
        np.array(list(itertools.product([0,1],repeat=3)),np.float32)])
    assert len(cases)==626
    text='\n'.join(' '.join(format(float(v),'.9g') for v in row) for row in cases)+'\n'
    runner=RUNNER.replace('ram_probe_v11.ino','h50_dense.ino')
    with tempfile.TemporaryDirectory(prefix='h50-host-') as name:
        temp=Path(name);(temp/'Arduino.h').write_text(STUB);(temp/'main.cpp').write_text(runner)
        exe=temp/'verify'
        base=['g++','-std=c++11','-ffp-contract=off','-DRAM_HOST_TEST=1',f'-I{temp}',f'-I{folder}',str(temp/'main.cpp')]
        execute([*base,'-O2','-fsanitize=address,undefined','-fno-omit-frame-pointer','-o',str(exe)])
        actual=np.loadtxt(io.StringIO(execute([str(exe),'predict'],input=text)))
        reference=dense_layer_references(layers,cases)[-1]
        assert np.allclose(actual[:,:3],reference,rtol=1e-6,atol=1e-6)
        pixels=np.floor(np.clip(reference.astype(float),0,1)*255+.5).astype(int)
        assert np.array_equal(actual[:,3:],pixels)
        smoke=execute([str(exe),'smoke'])
        assert 'NO_ARDUINO_RAM_MEASUREMENT' in smoke
        # Host mock clock values are deliberately not saved as device timing.
        optimized=temp/'optimized'
        execute([*base,'-Os','-flto','-o',str(optimized)])
        execute([str(optimized),'smoke'])
        symbols=execute(['nm','-S','-C',str(optimized)])
        for array in arrays:
            match=re.search(r'(?m)^\s*[0-9a-f]+\s+([0-9a-f]+)\s+([A-Za-z])\s+ram_model::'+array['name']+r'$',symbols)
            assert match and int(match[1],16)==array['bytes'] and match[2] in 'dD'
    result={'status':'PASS','scope':'HOST_CPP_VERIFICATION;NOT_ARDUINO_EXECUTION',
        'cases':626,'RGB8_exact':True,'max_abs_FP32_error':float(np.max(np.abs(actual[:,:3]-reference))),
        'asan_ubsan':'PASS','writable_model_symbols_LTO':'PASS','model_write_and_restore':'PASS',
        'startup_model_bytes_preserved':'PASS','model_array_bytes':11612,
        'firmware_sha256':metadata['firmware_sha256'],'header_sha256':metadata['header_sha256']}
    (HERE/'host_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

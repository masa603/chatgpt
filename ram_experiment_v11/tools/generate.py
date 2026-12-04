"""Export mutable RAM storage for the unchanged V10 weights and thresholds."""

import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
PACKAGE=ROOT/'experiment_report_v10'
sys.path[:0]=[str(ROOT/'archive/pruning')]
from export_csr_arduino import array_definition
from threshold_tools import load_model,prune


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def mutable_array(name,values,ctype):
    return array_definition(name,values,ctype).replace('const ','')


def generate():
    original=PACKAGE/'code/memory_probe_v10/memory_model_v10.h'
    metadata=json.loads((PACKAGE/'code/memory_probe_v10/conditions.json').read_text())
    header=original.read_text().replace('PROBE_H','RAM_H').replace('PROBE_CSR','RAM_CSR')
    header=header.replace('namespace memory_model','namespace ram_model')
    header=re.sub(r'\bconst\s+','',header)
    header=re.sub(r'constexpr\s+(?:int|size_t)\s+(\w+)=(.*?);',r'enum { \1=\2 };',header)
    header=re.sub(r'constexpr double THRESHOLD=(.*?);',r'#define RAM_THRESHOLD (\1)',header)
    header=header.replace('namespace ram_model {',
        '#if defined(__GNUC__)\n#define RAM_ARRAY __attribute__((used,section(".data.ram_model")))\n'
        '#else\n#error "GNU-compatible compiler required for writable-section verification."\n#endif\nnamespace ram_model {')
    header=re.sub(r'(?m)^((?:float|uint8_t|uint16_t)\s+(?:weight|bias|values|columns|rows)_[123]\[\d+\])\s*=',r'\1 RAM_ARRAY =',header)
    with (PACKAGE/'data/old_saved_input9.csv').open() as f:rows=list(csv.DictReader(f))
    inputs=np.array([[r[f'input_{c}'] for c in 'rgb'] for r in rows],np.float32)
    target=np.array([[r[f'target_{c}8'] for c in 'rgb'] for r in rows],np.uint8)
    header+='\nnamespace ram_fixture {\n'
    header+=mutable_array('inputs',inputs,'float')+mutable_array('target',target,'uint8_t')
    for i,condition in enumerate(metadata['conditions']):
        h=condition['H'];mode=condition['PROBE_CSR'];fmt=condition['format'].lower()
        ppm=PACKAGE/f'source_snapshot/teacher_result_v10/site_outputs/h{h}_{fmt}.ppm'
        values=ppm.read_text().split();assert values[:4]==['P3','3','3','255']
        expected=np.array(values[4:],np.uint8).reshape(9,3)
        header+=('#if' if i==0 else '#elif')+f' RAM_H == {h} && RAM_CSR == {mode}\n'
        header+=mutable_array('expected',expected,'uint8_t')
        layers=load_model(PACKAGE/f'source_snapshot/teacher_result_v10/models/h{h}/model_parameters.h')
        if mode:layers=prune(layers,condition['threshold'])
        arrays=[]
        for number,(w,b) in enumerate(layers,1):
            if mode:
                count=int(np.count_nonzero(w))
                arrays.extend([{'name':f'values_{number}','bytes':4*max(count,1)},
                    {'name':f'columns_{number}','bytes':max(count,1)},
                    {'name':f'rows_{number}','bytes':2*(w.shape[0]+1)}])
            else:arrays.append({'name':f'weight_{number}','bytes':w.nbytes})
            arrays.append({'name':f'bias_{number}','bytes':b.nbytes})
        assert sum(a['bytes'] for a in arrays)==condition['model_array_bytes']
        condition['RAM_H']=h;condition['RAM_CSR']=mode;condition['arrays']=arrays
        del condition['PROBE_CSR']
        condition['saved_input9_mse']=float(np.mean((expected.astype(float)-target)**2))
        condition['device_compile_status']='PENDING_USER_ARDUINO_BUILD'
        condition['device_execution_status']='NOT_RUN'
        condition['device_ram_bytes']=None
    header+='#endif\n}\n'
    assert not re.search(r'\bconst\b|\bconstexpr\b',header)
    output=HERE/'ram_probe_v11/ram_model_v11.h';output.write_text(header)
    meta={'firmware':'RAM_PROBE_V11','created_date_japan':'2026-12-04',
        'model_generation':'FROZEN_V10_UNCHANGED','storage':'MUTABLE_INITIALIZED_RAM',
        'initialization':'Writable global initialized arrays; startup copies their initial values into RAM.',
        'training_data_sha256':metadata['training_data_sha256'],
        'reference_sha256':metadata['reference_sha256'],
        'original_v10_header_sha256':sha(original),'ram_header_sha256':sha(output),
        'declared_local_work_arrays_bytes':800,'stack_peak':'NOT_MEASURED',
        'fixture_ram_bytes':inputs.nbytes+target.nbytes+27,
        'physical_sensor_captures':0,'retraining':False,'new_threshold_selection':False,
        'conditions':metadata['conditions']}
    (HERE/'ram_probe_v11/conditions.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Exported8 RAM conditions without const/constexpr; frozen numbers and thresholds unchanged.')


if __name__=='__main__':generate()

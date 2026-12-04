"""Numerical and writable-storage checks on a PC; not Arduino RAM/timing measurements."""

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
ROOT=HERE.parent
PACKAGE=ROOT/'experiment_report_v10'
sys.path.insert(0,str(ROOT/'archive/pruning'))
from export_csr_arduino import dense_layer_references
from threshold_tools import load_model,prune

STUB=r'''
#pragma once
#include <cstdint>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#define HEX 16
#define F_CPU 48000000UL
class MockSerial {
public:
  std::ostringstream output;
  std::string incoming;
  void begin(int){}
  int available(){return static_cast<int>(incoming.size());}
  int read(){int c=incoming[0];incoming.erase(0,1);return c;}
  template<class T>void print(T value){output<<value;}
  void print(unsigned char value){output<<static_cast<unsigned int>(value);}
  template<class T>void print(T value,int base){if(base==16)output<<std::hex<<value<<std::dec;else output<<value;}
  void print(double value,int digits){output<<std::fixed<<std::setprecision(digits)<<value;}
  template<class T>void println(T value){print(value);output<<'\n';}
  template<class T>void println(T value,int digits){print(value,digits);output<<'\n';}
  void println(){output<<'\n';}
};
extern MockSerial Serial;
void delay(unsigned long);
unsigned long micros();
'''

RUNNER=r'''
#include "Arduino.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>
MockSerial Serial;
void delay(unsigned long){}
unsigned long micros(){static unsigned long now=0;now+=100;return now;}
#include "ram_probe_v11.ino"
int main(int argc,char **argv){
  assert(argc==2);
  std::string mode=argv[1];
  if(mode=="predict"){
    float input[3],output[3];std::cout<<std::setprecision(9);
    while(std::cin>>input[0]>>input[1]>>input[2]){
      modelPredict(input,output);
      for(int c=0;c<3;c++)std::cout<<output[c]<<' ';
      for(int c=0;c<3;c++)std::cout<<rgb8(output[c])<<(c==2?'\n':' ');
    }
  }else{
    std::vector<std::vector<uint8_t>> saved;
    for(RAMBlock &block:modelBlocks)saved.emplace_back(block.address,block.address+block.bytes);
    setup();
    assert(ramReady);
    for(size_t i=0;i<saved.size();i++)assert(std::memcmp(saved[i].data(),modelBlocks[i].address,modelBlocks[i].bytes)==0);
    assert(replaySavedInput());
    float input[3]={.2f,.4f,.6f},before[3],after[3];
    modelPredict(input,before);
    float bias=ram_model::bias_3[0];ram_model::bias_3[0]=bias+0.125f;
    modelPredict(input,after);assert(std::fabs(after[0]-before[0])>.1f);
    ram_model::bias_3[0]=bias;modelPredict(input,after);
    for(int c=0;c<3;c++)assert(before[c]==after[c]);
    Serial.incoming="i\nr\nt\n";while(Serial.available())loop();
    assert(Serial.output.str().find("RGB8_MATCH_FROZEN_REFERENCE=FAIL")==std::string::npos);
    assert(Serial.output.str().find("RAM SINGLE MODEL BENCHMARK END")!=std::string::npos);
    std::cout<<Serial.output.str();
  }
}
'''


def execute(command,**kwargs):
    r=subprocess.run(command,capture_output=True,text=True,**kwargs)
    if r.returncode:raise RuntimeError(f'{command}\n{r.stderr}')
    return r.stdout


def verify():
    folder=HERE/'ram_probe_v11'
    metadata=json.loads((folder/'conditions.json').read_text())
    records=[];fresh_segments=[]
    paths=[PACKAGE/'data'/n for n in ['training135.csv','old_saved_input9.csv','threshold_validation128.csv']]
    paths+=sorted((PACKAGE/'source_snapshot/teacher_result_v10/fresh_readings').glob('capture_*/inputs.csv'))
    for path in paths:
        with path.open() as f:current=list(csv.DictReader(f))
        if path.parent.name.startswith('capture_'):
            fresh_segments.append((int(path.parent.name.split('_')[1]),len(records),current))
        records+=current
    assert len(fresh_segments)==10 and all(len(rows)==9 for _,_,rows in fresh_segments)
    with (PACKAGE/'data/physical10_mse_all80.csv').open() as f:
        original_mse={(int(r['capture_counter']),int(r['H']),r['format']):r for r in csv.DictReader(f)}
    replay_rows=[]
    cases=np.concatenate([np.array([[r[f'input_{c}'] for c in 'rgb'] for r in records],np.float32),
        np.random.default_rng(42).random((256,3),dtype=np.float32),
        np.array(list(itertools.product([0,1],repeat=3)),np.float32)])
    assert len(cases)==626,len(cases)
    input_text='\n'.join(' '.join(format(float(v),'.9g') for v in row) for row in cases)+'\n'
    for name in ['ram_probe_v11.ino','ram_model_v11.h']:
        assert not re.search(r'\bconst\b|\bconstexpr\b',(folder/name).read_text()),name
    report={'scope':'HOST_ONLY; no Arduino RAM numbers or physical timing measured',
        'date_japan':'2026-12-04','new_training':False,'new_sensor_capture':False,
        'Arduino_compilation':'PENDING_USER_BUILD','conditions':[]}
    with tempfile.TemporaryDirectory(prefix='ram-v11-host-') as name:
        temp=Path(name);(temp/'Arduino.h').write_text(STUB);(temp/'main.cpp').write_text(RUNNER)
        for condition in metadata['conditions']:
            h,mode=condition['RAM_H'],condition['RAM_CSR']
            defines=[f'-DRAM_H={h}',f'-DRAM_CSR={mode}','-DRAM_HOST_TEST=1']
            includes=[f'-I{temp}',f'-I{folder}']
            exe=temp/f'h{h}_{mode}'
            command=['g++','-std=c++11','-ffp-contract=off',*defines,*includes,str(temp/'main.cpp')]
            execute([*command,'-O2','-fsanitize=address,undefined','-fno-omit-frame-pointer','-o',str(exe)])
            actual=np.loadtxt(io.StringIO(execute([str(exe),'predict'],input=input_text)))
            model=load_model(PACKAGE/f'source_snapshot/teacher_result_v10/models/h{h}/model_parameters.h')
            if mode:model=prune(model,condition['threshold'])
            expected=dense_layer_references(model,cases)[-1]
            assert actual.shape==(626,6)
            assert np.allclose(actual[:,:3],expected,rtol=1e-6,atol=1e-6)
            pixels=np.floor(np.clip(expected.astype(float),0,1)*255+.5).astype(int)
            assert np.array_equal(actual[:,3:],pixels)
            for capture,start,rows in fresh_segments:
                predicted=actual[start:start+9,3:].astype(int)
                targets=np.array([[r[f'target_{c}8'] for c in 'rgb'] for r in rows],int)
                ppm=PACKAGE/f'color_images/capture_{capture:02}/h{h}_{condition["format"].lower()}.ppm'
                saved_pixels=np.array(ppm.read_text().split()[4:],int).reshape(9,3)
                assert np.array_equal(predicted,saved_pixels)
                mse=float(np.mean((predicted-targets)**2))
                original=float(original_mse[capture,h,condition['format']]['mse_from_received_ppm'])
                assert abs(mse-original)<1e-12
                replay_rows.append({'capture':capture,'H':h,'format':condition['format'],'colors':9,
                    'mse_pc_ram_code':mse,'mse_original_received_ppm':original,'max_rgb8_difference':0,
                    'scope':'PC_REPLAY_OF_ARCHIVED_PHYSICAL_INPUTS; NO_NEW_SENSOR_CAPTURE'})
            smoke=execute([str(exe),'smoke'])
            assert 'NO_ARDUINO_RAM_MEASUREMENT' in smoke
            optimized=temp/f'optimized_h{h}_{mode}'
            execute([*command,'-Os','-flto','-o',str(optimized)])
            execute([str(optimized),'smoke'])
            symbols=execute(['nm','-S','-C',str(optimized)])
            for array in condition['arrays']:
                match=re.search(r'(?m)^\s*[0-9a-f]+\s+([0-9a-f]+)\s+([A-Za-z])\s+ram_model::'+array['name']+r'$',symbols)
                assert match,(h,mode,array['name'])
                assert int(match[1],16)==array['bytes'],(h,mode,array,match[1])
                assert match[2] in 'dD',(h,mode,array['name'],match[2])
            report['conditions'].append({'H':h,'format':condition['format'],
                'FP32_and_RGB8_cases':626,'RGB8_exact':True,
                'max_abs_FP32_error':float(np.max(np.abs(actual[:,:3]-expected))),
                'asan_ubsan':'PASS','LTO_writable_symbols':'PASS','startup_preserves_every_model_byte':'PASS',
                'prediction_observes_RAM_write_and_restore':'PASS','saved9_replay':'PASS',
                'archived_physical90_RGB8_exact':True,
                'device_ram_bytes':None,'device_timing_us':None})
            print(f'PASS H={h} {condition["format"]}:626 cases,writable data,LTO,replay',flush=True)
        for h,mode in [(50,0),(40,2)]:
            r=subprocess.run(['g++','-std=c++11','-E',f'-DRAM_H={h}',f'-DRAM_CSR={mode}',
                '-DRAM_HOST_TEST=1',f'-I{temp}',f'-I{folder}',str(temp/'main.cpp')],capture_output=True)
            assert r.returncode!=0
    report['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [folder/'ram_probe_v11.ino',folder/'ram_model_v11.h',folder/'conditions.json']}
    assert len(replay_rows)==80
    with (HERE/'pc_replay_mse_all80.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(replay_rows[0]),lineterminator='\n');writer.writeheader()
        writer.writerows(sorted(replay_rows,key=lambda r:(r['capture'],r['H'],r['format'])))
    summary=[]
    for h in [40,60,80,100]:
        for fmt in ['DENSE','CSR']:
            values=[r['mse_pc_ram_code'] for r in replay_rows if r['H']==h and r['format']==fmt]
            summary.append({'H':h,'format':fmt,'archived_captures':10,
                'mean_mse':float(np.mean(values)),'sample_stddev_mse':float(np.std(values,ddof=1)),
                'min_mse':min(values),'max_mse':max(values),'reads_with_mse_le300':sum(v<=300 for v in values),
                'scope':'PC_REPLAY_OF_ARCHIVED_PHYSICAL_INPUTS; NOT_DEVICE_RAM_EXECUTION'})
    with (HERE/'pc_replay_mse_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(summary[0]),lineterminator='\n');writer.writeheader();writer.writerows(summary)
    report['archived_physical90_replayed_in_all8_conditions']=True
    report['all80_MSE_match_original_received_PPM']=True
    (HERE/'host_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS:8 conditions verified on PC;Arduino compile/RAM/run/timing remain pending.')


if __name__=='__main__':verify()

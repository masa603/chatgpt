"""Test the ELF reader and build-result recording with synthetic inputs only."""

import csv
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile

HERE=Path(__file__).resolve().parents[1]
FOLDER=HERE/'ram_probe_v11'
sys.path.insert(0,str(FOLDER))
from elf_ram import inspect_ram_elf


def synthetic_elf(path,arrays,flags=3,base=0x20000000):
    strings=b'\0';symbols=bytes(16);address=base;payload=bytearray()
    for array in arrays:
        symbol=f'_ZN9ram_model{len(array["name"])}{array["name"]}E'.encode()
        position=len(strings);strings+=symbol+b'\0'
        symbols+=struct.pack('<IIIBBH',position,address,array['bytes'],0x11,0,2)
        advance=(array['bytes']+3)//4*4
        address+=advance;payload+=bytes(advance)
    body=bytearray(52)
    names_offset=len(body);body+=strings
    data_offset=len(body);body+=payload
    symbols_offset=len(body);body+=symbols
    section_offset=len(body)
    sections=[(0,)*10,
        (0,3,0,0,names_offset,len(strings),0,0,1,0),
        (0,1,flags,base,data_offset,len(payload),0,0,4,0),
        (0,2,0,0,symbols_offset,len(symbols),1,1,4,16)]
    for section in sections:body+=struct.pack('<IIIIIIIIII',*section)
    identity=b'\x7fELF\x01\x01\x01'+bytes(9)
    body[:52]=struct.pack('<16sHHIIIIIHHHHHH',identity,2,40,1,0,0,section_offset,0,52,0,0,40,4,0)
    path.write_bytes(body)


def verify():
    spec=importlib.util.spec_from_file_location('ram_runner',FOLDER/'run_ram_builds.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='ram-tools-synthetic-only-') as name:
        temp=Path(name);elf=temp/'synthetic.elf'
        arrays=[{'name':'weight_1','bytes':12},{'name':'bias_1','bytes':4}]
        synthetic_elf(elf,arrays)
        assert inspect_ram_elf(elf,arrays)['model_array_bytes']==16
        rejected=0
        for flags,base in [(2,0x20000000),(3,0x00010000),(3,0x20008000)]:
            synthetic_elf(elf,arrays,flags,base)
            try:inspect_ram_elf(elf,arrays)
            except ValueError:rejected+=1
        assert rejected==3
        calls=[]

        def simulated_execute(base,arguments):
            record={'command':['SYNTHETIC_TOOL_TEST_ONLY',*arguments],'returncode':0,'stdout':'','stderr':''}
            if arguments[0]=='version':record['stdout']=json.dumps({'VersionString':'SYNTHETIC_TEST_ONLY'})
            elif arguments[:2]==['core','list']:
                record['stdout']=json.dumps([{'id':'arduino:renesas_uno','installed_version':'SYNTHETIC_TEST_ONLY'}])
            elif arguments[0]=='compile':
                selected=Path(arguments[-1]).name
                h=int(selected.split('_')[0][1:]);mode=int(selected.endswith('csr'))
                condition=next(c for c in module.METADATA['conditions'] if c['H']==h and c['RAM_CSR']==mode)
                calls.append((h,mode))
                # Deliberately constructed pass/overflow examples, never device measurements.
                if (h,mode) in [(80,0),(100,0)]:
                    record.update(returncode=1,stderr="SYNTHETIC_TEST_ONLY: region `RAM' overflowed by 1 byte")
                else:
                    work=Path(arguments[arguments.index('--build-path')+1]);work.mkdir()
                    synthetic_elf(work/(selected+'.elf'),condition['arrays'])
                    record['stdout']=json.dumps({'role':'SYNTHETIC_TEST_ONLY','sections':[
                        {'name':'text','size':100000,'max_size':262144},
                        {'name':'data','size':condition['model_array_bytes']+1000,'max_size':32768}]})
            else:raise AssertionError(arguments)
            return record

        module.execute=simulated_execute
        module.find_cli=lambda explicit=None:'SYNTHETIC_NOT_A_REAL_CLI'
        output=temp/'results'
        # Keep synthetic byte counts out of user-facing output and experiment logs.
        with redirect_stdout(io.StringIO()):
            assert module.main(['--output',str(output)])==0
        with (output/'ram_build_results.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(calls)==len(rows)==8
        assert sum(r['status']=='PASS' for r in rows)==6
        assert sum(r['status']=='RAM_OVERFLOW' for r in rows)==2
        assert all(r['device_execution_status']=='NOT_RUN' and r['stack_peak_status']=='NOT_MEASURED' for r in rows)
        assert all(not r['static_ram_used_bytes'] for r in rows if r['status']=='RAM_OVERFLOW')
    result={'scope':'SYNTHETIC_TESTS_ONLY; all fake CLI/ELF outputs discarded; not Arduino evidence',
        'writable_SRAM_accepted':True,'readonly_and_outside_SRAM_rejected':True,
        'eight_compile_records_and_overflow_classification':'PASS',
        'overflow_has_no_invented_memory_usage':True,'device_execution_never_claimed':True}
    (HERE/'tool_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS:synthetic ELF and runner tests;no Arduino measurements were generated or retained.')


if __name__=='__main__':verify()

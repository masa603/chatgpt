"""Compile the remaining six conditions and combine them with verified H60 logs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'ram_probe_v11'))
from elf_ram import inspect_ram_elf
from run_ram_builds import parse_memory


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool-root',type=Path,required=True)
    parser.add_argument('--work-root',type=Path,required=True)
    args=parser.parse_args()
    base=args.tool_root.resolve();work=args.work_root.resolve()
    output=HERE/'target_builds/full8'
    if (output/'summary.json').exists():raise FileExistsError('Verified run already exists;do not overwrite.')
    output.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    source=HERE/'ram_probe_v11'
    before={name:sha(source/name) for name in ['ram_probe_v11.ino','ram_model_v11.h','conditions.json']}
    previous=json.loads((HERE/'target_builds/h60/summary.json').read_text())
    linker=base/'user/hardware/arduino/renesas_uno/variants/UNOWIFIR4/fsp.ld'
    assert sha(linker)==previous['linker_script_sha256']
    assert previous['source_sketch_sha256']==before['ram_probe_v11.ino']
    assert previous['source_header_sha256']==before['ram_model_v11.h']
    for f in previous['files']:
        assert sha(HERE/'target_builds/h60'/f['path'])==f['sha256']
    metadata=json.loads((source/'conditions.json').read_text())
    records=[]
    for h in [40,60,80,100]:
        for mode,fmt in [(0,'DENSE'),(1,'CSR')]:
            if h==60:
                row=next(c.copy() for c in previous['conditions'] if c['format']==fmt)
                row['evidence_directory']=f'../h60/{fmt.lower()}'
                records.append(row);continue
            name=f'h{h}_{fmt.lower()}';destination=output/name;destination.mkdir(exist_ok=True)
            build=work/name
            condition=next(c for c in metadata['conditions'] if c['H']==h and c['RAM_CSR']==mode)
            command=[str(base/'arduino-cli'),'--config-file',str(base/'arduino-cli.yaml'),
                'compile','--clean','--fqbn','arduino:renesas_uno:unor4wifi',
                '--build-property',f'build.compiler_path={base}/gcc7/arm-none-eabi-gcc/7.3.1-1.2/bin/',
                '--build-property',f'runtime.tools.ctags.path={base}/ctags',
                '--build-property',f'build.extra_flags=-DRAM_H={h} -DRAM_CSR={mode}',
                '--build-path',str(build),'--jobs','4','--json',str(source)]
            r=subprocess.run(command,capture_output=True,text=True)
            (destination/'command.json').write_text(json.dumps(command,indent=2)+'\n')
            (destination/'compile.json').write_text(r.stdout)
            (destination/'compile.stderr').write_text(r.stderr)
            log=json.loads(r.stdout)
            text=log.get('compiler_out','')+log.get('compiler_err','')
            (destination/'compiler_output.txt').write_text(text)
            row={'H':h,'format':fmt,'model_array_bytes':condition['model_array_bytes'],
                'flash_bytes':None,'static_ram_bytes':None,'compile_returncode':r.returncode,
                'physical_execution':'NOT_RUN','scope':'CLOUD_UNO_R4_WIFI_TARGET_BUILD;DEFAULT_CORE_MEMORY_LAYOUT_UNCHANGED',
                'evidence_directory':name}
            if r.returncode==0 and log.get('success'):
                sizes=parse_memory(r.stdout,r.stderr)
                row.update(status='PASS',flash_bytes=sizes['flash_used_bytes'],
                    static_ram_bytes=sizes['static_ram_used_bytes'],
                    remaining_after_static_bytes=sizes['remaining_after_static_bytes'])
                layout=inspect_ram_elf(build/'ram_probe_v11.ino.elf',condition['arrays'])
                assert layout['model_array_bytes']==condition['model_array_bytes']
                (destination/'elf_ram_layout.json').write_text(json.dumps(layout,indent=2)+'\n')
                row['writable_sram_check']=layout['status']
            else:
                if re.search(r'region\s+[`\'\"]?RAM.*(?:overflowed|will not fit)|will not fit in region\s+[`\'\"]?RAM',text,re.I):
                    row['status']='LINK_ERROR_RAM_CAPACITY'
                elif '.stack_dummy' in text and 'overlaps section .heap' in text:
                    row['status']='LINK_ERROR_RAM_LAYOUT_OVERLAP'
                else:row['status']='BUILD_ERROR_OTHER'
                row['error_message']=log.get('compiler_err','')
                overflow=re.search(r'region\s+[`\'\"]?RAM[\'`\"]?\s+overflowed by\s+(\d+)\s+bytes',text,re.I)
                if overflow:row['linker_reported_RAM_overflow_bytes']=int(overflow[1])
            artifacts={}
            with zipfile.ZipFile(destination/'artifacts.zip','w',zipfile.ZIP_DEFLATED) as z:
                for suffix in ['elf','map','bin']:
                    p=build/f'ram_probe_v11.ino.{suffix}'
                    if p.exists():z.write(p,p.name);artifacts[p.name]=sha(p)
            row['artifacts_sha256']=artifacts
            (destination/'result.json').write_text(json.dumps(row,indent=2)+'\n')
            records.append(row)
            print(json.dumps({k:row[k] for k in ['H','format','status','flash_bytes','static_ram_bytes']}),flush=True)
    assert before=={name:sha(source/name) for name in before}
    assert sha(linker)==previous['linker_script_sha256']
    assert len(records)==8
    shutil.copyfile(HERE/'target_builds/h60/toolchain_provenance.json',output/'toolchain_provenance.json')
    result={'date_japan':'2026-12-04','conditions':records,'fqbn':previous['fqbn'],
        'environment':previous['environment'],'scope':'ALL8_ACTUAL_UNO_R4_WIFI_TARGET_BUILDS;NO_PHYSICAL_EXECUTION',
        'source_sketch_sha256':before['ram_probe_v11.ino'],'source_header_sha256':before['ram_model_v11.h'],
        'source_conditions_sha256':before['conditions.json'],'linker_script_sha256':previous['linker_script_sha256'],
        'reused_verified_H60_evidence':'../h60/summary.json','newly_compiled_conditions':6,
        'source_or_heap_or_stack_modified_to_force_failure':False,'retraining':False,'new_sensor_captures':0,
        'files':[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)}
            for p in sorted(output.rglob('*')) if p.is_file()]}
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['H','format','status','model_array_bytes','flash_bytes','static_ram_bytes','physical_execution','evidence_directory']
    with (output/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,lineterminator='\n');writer.writeheader()
        writer.writerows({k:r.get(k) for k in fields} for r in records)
    print('All8 target-build records saved;no physical execution or timing performed.',flush=True)


if __name__=='__main__':main()

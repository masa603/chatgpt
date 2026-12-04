"""Compile the genuine H50 sketch and retain actual ARM ELF and CLI evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/'ram_probe_v11'))
from elf_ram import inspect_ram_elf


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli',default='arduino-cli')
    parser.add_argument('--config-file',type=Path)
    parser.add_argument('--compiler-path',type=Path)
    parser.add_argument('--ctags-path',type=Path)
    parser.add_argument('--build-path',type=Path,required=True)
    args=parser.parse_args()
    output=HERE/'build_evidence';output.mkdir(exist_ok=True)
    cli=[args.cli]
    if args.config_file:cli+=['--config-file',str(args.config_file)]
    command=cli+['compile','--fqbn','arduino:renesas_uno:unor4wifi',
        '--build-path',str(args.build_path),'--jobs','4','--json']
    if args.compiler_path:command+=['--build-property',f'build.compiler_path={args.compiler_path}/']
    if args.ctags_path:command+=['--build-property',f'runtime.tools.ctags.path={args.ctags_path}']
    command+=[str(HERE/'h50_dense')]
    result=subprocess.run(command,capture_output=True,text=True)
    (output/'compile.json').write_text(result.stdout)
    (output/'compile.stderr').write_text(result.stderr)
    log=json.loads(result.stdout)
    (output/'compiler_output.txt').write_text(log.get('compiler_out','')+log.get('compiler_err',''))
    versions=subprocess.run(cli+['version','--json'],capture_output=True,text=True,check=True)
    environment={'date_japan':'2026-12-04','command':command,'returncode':result.returncode,
        'cli':json.loads(versions.stdout),'fqbn':'arduino:renesas_uno:unor4wifi',
        'scope':'CLOUD_CROSS_COMPILE_FOR_UNO_R4_WIFI;NO_PHYSICAL_BOARD_EXECUTION',
        'compiler_path_override':str(args.compiler_path) if args.compiler_path else None,
        'warnings':log.get('warnings',[])}
    if args.compiler_path:
        compiler=subprocess.run([str(args.compiler_path/'arm-none-eabi-g++'),'--version'],capture_output=True,text=True,check=True)
        environment['compiler_version']=compiler.stdout.splitlines()[0]
    (output/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    if result.returncode or not log.get('success'):raise RuntimeError('Compilation failed;see retained original logs.')
    files={}
    for suffix in ['elf','map','bin','hex']:
        name=f'h50_dense.ino.{suffix}';source=args.build_path/name
        if source.exists():
            destination=output/name;shutil.copyfile(source,destination);files[name]=sha(destination)
    metadata=json.loads((HERE/'h50_dense/model_metadata.json').read_text())
    layout=inspect_ram_elf(output/'h50_dense.ino.elf',metadata['arrays'])
    (output/'elf_ram_layout.json').write_text(json.dumps(layout,indent=2)+'\n')
    sections={r['name']:r['size'] for r in log['builder_result']['executable_sections_size']}
    summary={'status':'PASS','date_japan':'2026-12-04','H':50,'format':'DENSE',
        'Arduino_target_compile':'PASS','linked_model_writable_SRAM':'PASS',
        'flash_bytes':sections['text'],'static_RAM_bytes':sections['data'],
        'static_RAM_capacity_bytes':32768,'remaining_after_static_bytes':32768-sections['data'],
        'model_array_bytes':11612,'declared_local_work_array_bytes':800,
        'stack_peak_bytes':None,'Arduino_execution_status':'NOT_RUN',
        'physical_sensor_captures':0,'timing_us':None,
        'scope':'CLOUD_ARM_CROSS_COMPILATION;NOT_PHYSICAL_EXECUTION',
        'compiler_version':environment.get('compiler_version'),
        'source_header_sha256':sha(HERE/'h50_dense/h50_parameters.h'),
        'source_sketch_sha256':sha(HERE/'h50_dense/h50_dense.ino'),
        'build_artifacts_sha256':files}
    (HERE/'target_build_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    model_summary=json.loads((HERE/'model/summary.json').read_text())
    model_summary['Arduino_compile_status']='PASS_CLOUD_ARM_CROSS_COMPILE'
    model_summary['Arduino_execution_status']='NOT_RUN'
    (HERE/'model/summary.json').write_text(json.dumps(model_summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':build()

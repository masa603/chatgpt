"""Build the report from physical colour records, checked replay, and device timing."""

import csv
from decimal import Decimal,ROUND_DOWN
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from report_figures import create_method_figures
from report_document_layout import finish_paragraph_indents,check_numbered_tables
from device_results import load_device_results,timing_condition_text,timing_table_rows,unpaired_timing_note

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
OLD=ROOT/'experiment_report_v10'
OUT=HERE/'report'
LAYOUT=ROOT/'archive/teacher_result_v10'
sys.path.insert(0,str(LAYOUT))
from report_layout import finish_docx,write_equation_record


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def mse(value):return format(Decimal(str(value)).quantize(Decimal('.01'),rounding=ROUND_DOWN),'.2f')


def function(source,signature):
    start=source.index(signature);brace=source.index('{',start);end=brace+1;depth=1
    while depth:
        if source[end]=='{':depth+=1
        elif source[end]=='}':depth-=1
        end+=1
    return source[start:end]


def annotate(code):
    lines=[]
    for line in code.splitlines():
        if not line.strip():continue
        text=line.strip()
        if text.startswith('void sparseLayer'):comment='CSR形式の1層を計算する'
        elif text.startswith('RAM_NOINLINE'):comment='100推論分の経過時間を返す'
        elif text.startswith('for(int r='):comment='出力の各行を順に処理する'
        elif text.startswith('float value='):comment='バイアスから積和計算を始める'
        elif text.startswith('for(uint16_t'):comment='この行に残った重みだけを読む'
        elif 'layer.values[k]' in text:comment='列番号に対応する入力と重みの積を加える'
        elif text.startswith('output[r]='):comment='隠れ層だけReLUを適用する'
        elif text.startswith('float output'):comment='出力用の作業配列を用意して合計を初期化する'
        elif text.startswith('uint32_t begin'):comment='開始時刻を取得する'
        elif text.startswith('for(int call='):comment='100回繰り返す'
        elif text.startswith('int point='):comment='保存済み9入力を巡回する'
        elif text.startswith('modelPredict('):comment='選択したRAMモデルを計算する'
        elif text.startswith('checksum+='):comment='結果を合計し計算出力を使用する'
        elif text.startswith('return static_cast'):comment='終了と開始の時刻差を返す'
        else:comment='処理ブロックの終わり'
        lines.append(line+' // '+comment)
    annotated='\n'.join(lines)
    tokens=lambda s:re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
    assert tokens(annotated)==tokens(code)
    return annotated


def audit_threshold_selection(selections):
    """Explain the frozen selection from preserved records without selecting again."""
    trace = {}
    for hidden, summary in sorted(selections.items()):
        path = OLD / f'source_snapshot/teacher_result_v10/selection/h{hidden}/candidates.csv'
        candidates = read(path)
        eligible = sorted((row for row in candidates if row['plan_eligible'] == 'True'),
                          key=lambda row: (int(row['csr_bytes']), float(row['validation_mse']), float(row['threshold'])))
        chosen = summary['selected']
        position = next(i for i, row in enumerate(eligible)
                        if float(row['threshold']) == chosen['threshold'])
        checked = eligible[:position+1]
        for i, row in enumerate(checked):
            assert int(row['csr_bytes']) < int(row['dense_bytes'])
            assert float(row['validation_mse']) <= summary['dense_validation_mse'] * 1.05
            assert row['training9_mse'] not in ['', 'None']
            assert (float(row['training9_mse']) <= 300) == (i == position)
        assert all(row['training9_mse'] in ['', 'None'] for row in eligible[position+1:])
        assert int(checked[-1]['csr_bytes']) == chosen['csr_bytes']
        assert float(checked[-1]['training9_mse']) == chosen['training9_mse']
        trace[hidden] = {
            'source_path': str(path.relative_to(ROOT)), 'source_sha256': sha(path),
            'candidate_count': len(candidates), 'capacity_and_validation_pass_count': len(eligible),
            'training9_checked_count': len(checked), 'preceding_checked_failures': position,
            'previous_rejected': checked[-2] if position else None,
            'selected': chosen, 'selection_status': summary['selection_status'],
        }
    record = {'role': 'EXPLANATION_AND_AUDIT_OF_FROZEN_SELECTION;NO_RESELECTION',
              'objective': 'Minimum numeric-array bytes subject to recorded validation and known-colour limits',
              'order': ['csr_bytes', 'validation_mse', 'threshold'],
              'conditions': trace, 'new_readings_or_new_training': False}
    (OUT/'threshold_selection_trace.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    case = trace[60]
    example = []
    for row, label in [(case['previous_rejected'], '不採用'), (case['selected'], '採用')]:
        change = 100*(float(row['validation_mse'])/selections[60]['dense_validation_mse']-1)
        example.append(f"| {float(row['threshold']):.8f} | {int(row['csr_bytes']):,} | {change:+.2f}% | {mse(row['training9_mse'])} | {label} |")
    return record, '\n'.join(example), case['preceding_checked_failures']


def plots(rows,device):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    figure,axes=plt.subplots(2,2,figsize=(11.2,7),sharex=True,sharey=True)
    for ax,h in zip(axes.flat,[40,60,80,100]):
        for fmt,color in [('DENSE','#3569a5'),('CSR','#d58439')]:
            selected=sorted((r for r in rows if int(r['H'])==h and r['format']==fmt),key=lambda r:int(r['capture_counter']))
            ax.plot([int(r['capture_counter']) for r in selected],[float(r['mse_from_received_ppm']) for r in selected],
                marker='o',ms=4,label='Dense' if fmt=='DENSE' else '枝刈り＋CSR',color=color)
        ax.axhline(300,color='#ac3345',linestyle='--',label='目標300')
        ax.set_title(f'H = {h}');ax.set_yscale('log');ax.set_ylim(.8,4500)
        ax.set_xticks(range(1,11));ax.grid(alpha=.2,which='both')
        ax.set_xlabel('実機での色の読取回');ax.set_ylabel('実機読取時のMSE')
    axes[0,0].legend(fontsize=10)
    figure.suptitle('実機で取得した9色×10回のMSE')
    figure.tight_layout(rect=(0,0,1,.96))
    for extension in ['png','pdf']:figure.savefig(OUT/f'figures/pc_replay_mse.{extension}',dpi=180)
    plt.close(figure)
    figure,ax=plt.subplots(figsize=(9,4));x=np.arange(4);width=.35
    for fmt,offset,color in [('dense',-width/2,'#3569a5'),('csr',width/2,'#d58439')]:
        ax.bar(x+offset,[int(device[h][fmt+'_model_bytes'])/1024 for h in [40,60,80,100]],
            width,label='Dense' if fmt=='dense' else '枝刈り＋CSR',color=color)
    ax.axhline(32,color='#ac3345',linestyle='--',label='ボードのRAM総容量32 KiB')
    ax.set_xticks(x,['40','60','80','100']);ax.set_xlabel('隠れ層の大きさ H')
    ax.set_ylabel('モデル数値配列の論理容量（KiB）');ax.set_title('共通変数・メタデータ・スタックを除く手計算')
    ax.legend(fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);figure.tight_layout()
    for extension in ['png','pdf']:figure.savefig(OUT/f'figures/model_ram_capacity.{extension}',dpi=180)
    plt.close(figure)


def build():
    OUT.mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
    original_report={name:sha(OLD/name) for name in ['report.pdf','report.md','report.docx','report.tex']}
    host=json.loads((HERE/'host_verification.json').read_text())
    assert host['all80_MSE_match_original_received_PPM']
    assert host['files_sha256']['ram_probe_v11.ino']==sha(HERE/'ram_probe_v11/ram_probe_v11.ino')
    rows=read(OLD/'data/physical10_mse_all80.csv');stats=read(OLD/'data/physical10_mse_summary.csv')
    assert len(rows)==80 and len(stats)==8
    replay={(int(r['capture']),int(r['H']),r['format']):r for r in read(HERE/'pc_replay_mse_all80.csv')}
    colour_sources={}
    for capture in range(1,11):
        directory=OLD/f'raw_logs/physical10/capture_{capture:02d}'
        log=(directory/'normalized_log.txt').read_text()
        assert 'FIRMWARE=TEACHER_FRESH_V10' in log and 'INPUT_SOURCE=NEW_PHYSICAL_SENSOR_READINGS' in log
        captured=read(directory/'mse.csv')
        assert len(captured)==8
        for item in captured:
            key=(capture,int(item['H']),item['format'])
            assert f"new_learning_chart_read,{item['H']},{item['format']},9,{item['mse_device']}" in log
            measured=float(item['mse_from_received_ppm'])
            assert abs(float(item['mse_device'])-measured)<=0.00000051
            assert abs(float(replay[key]['mse_pc_ram_code'])-measured)<1e-10
            assert int(replay[key]['max_rgb8_difference'])==0
        for name in ['submitted_log.txt','normalized_log.txt','mse.csv']:
            colour_sources[str((directory/name).relative_to(ROOT))]=sha(directory/name)
    device={int(r['H']):r for r in read(OLD/'data/fixed_input_device_timing_capacity.csv')}
    baseline={(int(r['H']),r['format']):r for r in read(HERE/'pc_replay_mse_summary.csv')}
    for row in stats:
        previous=baseline[int(row['H']),row['format']]
        assert abs(float(previous['mean_mse'])-float(row['mean_mse']))<1e-10
        assert abs(float(previous['sample_stddev_mse'])-float(row['sample_stddev_mse']))<1e-10
    selections={h:json.loads((OLD/f'source_snapshot/teacher_result_v10/selection/h{h}/summary.json').read_text()) for h in device}
    selection_trace, selection_example, preceding_failures = audit_threshold_selection(selections)
    correction_path=HERE/'reference/instructor_correction.json'
    correction=json.loads(correction_path.read_text())
    assert sha(ROOT/correction['original_document'])==correction['original_document_sha256']
    assert correction['scope']=='TEACHING_REFERENCE_EXAMPLE; NOT_STUDENT_DEVICE_MEASUREMENTS'
    instructor_example=correction['corrected_reference']
    h50=json.loads((HERE/'h50/target_build_summary.json').read_text())
    h50_stats=read(HERE/'h50/pc_replay_summary.csv')[0]
    assert h50['Arduino_target_compile']=='PASS' and h50['Arduino_execution_status']=='NOT_RUN'
    assert h50['source_sketch_sha256']==sha(HERE/'h50/h50_dense/h50_dense.ino')
    h60_path=HERE/'target_builds/h60/summary.json'
    h60=json.loads(h60_path.read_text())
    assert h60['source_sketch_sha256']==sha(HERE/'ram_probe_v11/ram_probe_v11.ino')
    assert h60['source_header_sha256']==sha(HERE/'ram_probe_v11/ram_model_v11.h')
    all_builds_path=HERE/'target_builds/full8/summary.json'
    all_builds=json.loads(all_builds_path.read_text())
    assert all_builds['source_sketch_sha256']==h60['source_sketch_sha256']
    assert all_builds['source_header_sha256']==h60['source_header_sha256']
    builds={(c['H'],c['format']):c for c in all_builds['conditions']}
    assert len(builds)==8
    assert builds[60,'DENSE']['status']=='LINK_ERROR_RAM_LAYOUT_OVERLAP'
    assert builds[60,'CSR']['status']=='PASS'
    physical,all_physical_runs,all_physical_pairs=load_device_results(HERE)
    physical_runs={k:v for k,v in all_physical_runs.items() if k[0] in [40,60,80,100]}
    physical_pairs=[p for p in all_physical_pairs if p['H'] in [40,60,80,100]]
    h50_run=all_physical_runs[50,'DENSE']
    button_path=HERE/'reference/button_operation_confirmation.json'
    button_operation=json.loads(button_path.read_text())
    assert button_operation['archived_source_sha256']==sha(ROOT/button_operation['archived_source'])
    assert not button_operation['measurement_source_settings_verified']
    report_date='2026-12-11'  # Document revision date; measurement and reception dates stay unchanged.
    year,month,day=map(int,report_date.split('-'))
    measured_conditions=physical['completed_conditions']
    pair40=next(p for p in physical_pairs if p['H']==40)
    for name in ['comparison_flow.png','theory_network.png','theory_learning.png','theory_pruning_csr.png','circuit.png']:
        shutil.copyfile(OLD/'figures'/name,OUT/'figures'/name)
    plots(rows,device)
    method_figures=create_method_figures(OLD/'data/training135.csv',OUT/'figures',ROOT,physical)
    source=(OLD/'report.md').read_text()
    metadata=source.split('# はじめに',1)[0]
    metadata=re.sub(r'2026年\d+月\d+日',f'{year}年{month}月{day}日',metadata)
    theory=(HERE/'report_sources/theory.md').read_text()
    explanations=json.loads((HERE/'report_sources/equation_explanations.json').read_text())
    explained=[]
    def expand_equation(match):
        identifier=match[1];explained.append(identifier)
        return match[0]+'\n\n'+explanations[identifier]
    theory=re.sub(r'(?ms)^::: \{#(eq:[\w-]+) \.numbered-equation\}\n.*?^:::[ \t]*$',expand_equation,theory)
    assert set(explained)==set(explanations) and len(explained)==17
    selected=lambda name:(HERE/f'report_sources/{name}.md').read_text()
    for name in ['introduction','ending']:
        assert not re.search(r'^#{2,} ',selected(name),re.M)
    report=metadata+selected('introduction')+'\n'+theory+selected('methods')+'\n'+selected('results')+'\n'+selected('ending')+'\n'
    bibliography='# 参考文献'+source.split('# 参考文献',1)[1].split('# 付録：',1)[0]
    appendix='# 付録：実機読取の各回MSEと使用コード\n\n'+source.split('# 付録：各回の実測値と再現資料',1)[1].split('## コメント付きコード',1)[0]
    appendix=appendix.replace('## 全10回のDense MSE','## 実機読取10回分のDense MSE')
    appendix=appendix.replace('## 全10回の枝刈り＋CSR MSE','## 実機読取10回分の枝刈り＋CSR MSE')
    appendix=appendix.replace('使用コード・集計CSV・元ログと再計算手順は同梱READMEに，各ファイルのSHA-256（256-bit Secure Hash Algorithm）は `manifest.json` に示す．',
        '使用コード・PC再評価CSV・実機取得手順は同梱READMEに示す．SHA-256（256-bit Secure Hash Algorithm）で元モデルと出力ファイルを識別した．元の実測ログは採取時の記録として保持した．')
    appendix=appendix.replace('## 実機読取10回分のDense MSE\n\n',
        '## 実機読取10回分のDense MSE\n\n各回のDenseのMSEを表13に示す．\n\n表13　実機読取10回分のDense MSE\n\n')
    appendix=appendix.replace('## 実機読取10回分の枝刈り＋CSR MSE\n\n',
        '## 実機読取10回分の枝刈り＋CSR MSE\n\n各回の枝刈り＋CSRのMSEを表14に示す．\n\n表14　実機読取10回分の枝刈り＋CSR MSE\n\n')
    appendix=appendix.replace('全行の重要度を等しくしたMSEを示す．学習損失や新規10回のMSEとは異なる．',
        '表15に，全行の重要度を等しくした学習入力のMSEを示す．学習損失や新規10回のMSEとは異なる．\n\n表15　学習135行と3×3学習111行の重みなしMSE')
    appendix=appendix.replace('## 学習135行の重みなしMSE',
        '\\Needspace{14\\baselineskip}\n\n## 学習135行の重みなしMSE')
    appendix=appendix.replace('\\Needspace{16\\baselineskip}', '\\Needspace{22\\baselineskip}')
    implementation=(HERE/'ram_probe_v11/ram_probe_v11.ino').read_text()
    csr=annotate(function(implementation,'void sparseLayer('))
    timer=annotate(function(implementation,'RAM_NOINLINE uint32_t timeGroup('))
    appendix+='\n## コメント付きコード\n\n### CSR層の推論\n\n```cpp\n'+csr+'\n```\n\n### 100推論の時間計測\n\n```cpp\n'+timer+'\n```\n'
    reference_timing='''
## 以前の構成で取得した推論時間

以下は読取専用配列と8条件を含む以前のプログラムで，保存9入力，10推論の準備後に100推論×5組を測定した参考値である．現在のRAM配列・単独条件の表11とは構成が異なるため，現在の速度短縮率へ混ぜない．

\\Needspace{11\\baselineskip}

表12　読取専用配列を用いた実機推論時間の参考値（µs/推論）

| H | Dense 平均±SD | CSR 平均±SD | 時間短縮率 |
| --- | ---: | ---: | ---: |
@@OLD_TIMING@@
'''
    appendix_title='# 付録：実機読取の各回MSEと使用コード\n\n'
    assert appendix.startswith(appendix_title)
    appendix=appendix_title+reference_timing+'\n'+appendix[len(appendix_title):]
    report+=bibliography+appendix
    paired=[]
    for h in device:
        differences=[]
        for capture in range(1,11):
            values={r['format']:float(r['mse_from_received_ppm']) for r in rows if int(r['H'])==h and int(r['capture_counter'])==capture}
            differences.append(values['CSR']-values['DENSE'])
        means={r['format']:float(r['mean_mse']) for r in stats if int(r['H'])==h}
        paired.append(f"| {h} | {mse(np.mean(differences))} | {mse(np.std(differences,ddof=1))} | {100*(means['CSR']/means['DENSE']-1):+.2f}% |")
    payload=[];validation=[];statuses=[]
    for h,s in selections.items():
        c=s['selected'];d=device[h]
        payload.append(f"| {h} | {c['threshold']:.8f} | {c['nonzero']} | {c['sparsity_pct']:.2f}% | {int(d['dense_model_bytes']):,} | {int(d['csr_model_bytes']):,} | {float(d['model_payload_reduction_percent']):.2f}% |")
        validation.append(f"| {h} | {mse(s['dense_validation_mse'])} | {mse(c['validation_mse'])} | {c['mse_increase_pct']:+.2f}% | {mse(c['training9_mse'])} |")
        for fmt in ['DENSE','CSR']:
            if (h,fmt) in builds:
                actual=builds[h,fmt]
                status={'PASS':'成功（RAM配置確認済み）',
                    'LINK_ERROR_RAM_LAYOUT_OVERLAP':'リンク失敗（RAM領域重複）',
                    'LINK_ERROR_RAM_CAPACITY':'リンク失敗（RAM容量不足）'}.get(actual['status'],'失敗（元ログ参照）')
                ram=f"{actual['static_ram_bytes']:,}" if actual['static_ram_bytes'] is not None else '使用量表示なし'
            else:ram,status='未取得','未取得'
            statuses.append(f"| {h} | {fmt} | {int(d[fmt.lower()+'_model_bytes']):,} | {ram} | {status} |")
    replacements={
        'DEVICE_TIMING':timing_table_rows(physical_runs,physical_pairs),
        'TIME_CONDITIONS':timing_condition_text(physical_runs),
        'SINGLE_TIMING_NOTES':unpaired_timing_note(physical_runs,physical_pairs),
        'H40_DENSE_US':f"{pair40['dense_mean_us']:.3f}",'H40_CSR_US':f"{pair40['csr_mean_us']:.3f}",
        'H40_TIME_REDUCTION':f"{pair40['time_reduction_percent']:.2f}",
        'H50_DEVICE_US':f"{h50_run['mean_us_per_inference']:.3f}",
        'H50_DEVICE_SD':f"{h50_run['sample_sd_of_group_means_us']:.4f}",
        'H50_DEVICE_MSE9':mse(h50_run['saved_input9_mse']),
        'H50_CONFIRMATION':f"追加のH50 Denseは，専用のh50_dense.inoとh50_parameters.hを用い，クラウド上でUNO R4 WiFi向けのコンパイルに成功した．Flashは{h50['flash_bytes']:,} byte，静的RAMは{h50['static_RAM_bytes']:,} byte，モデル配列は{h50['model_array_bytes']:,} byteだった．これらはGCC 7.3.1のビルド結果であり，元ログ・ELF・配置確認はh50/build_evidenceに保持した．\n\n同じH50モデルをGCC 7.2.1，48 MHzの実機へ書き込み，全6配列のRAM配置と保存9入力の参照RGB一致を確認した．平均推論時間は{h50_run['mean_us_per_inference']:.3f} µs，5組の平均時間の標本SDは{h50_run['sample_sd_of_group_means_us']:.4f} µsで，保存9入力の再生MSEは{mse(h50_run['saved_input9_mse'])}だった．実機ログはdevice_measurements/2026-12-09/h50_denseに保存した．新たな紙の読取は行っておらず，保存10回分をPCで再計算した平均MSE{mse(h50_stats['mean_mse'])}とは別の入力群である．H50は学習の初期条件が異なるため，上の8条件とは別の追加確認として扱う．",
        'INSTRUCTOR_REFERENCE':"教授から指定された60次元の条件を実際にコンパイルして確認した．DenseはRAM上のヒープとスタックの領域重複によってリンクで失敗し，枝刈り＋CSRは成功した．",
        'SUMMARY':'\n'.join(f"| {r['H']} | {r['format']} | {mse(r['mean_mse'])} | {mse(r['sample_stddev_mse'])} | {mse(r['min_mse'])} | {mse(r['max_mse'])} | {r['reads_with_mse_le300']}/10 |" for r in stats),
        'PAIRED':'\n'.join(paired),'PAYLOAD':'\n'.join(payload),'VALIDATION':'\n'.join(validation),
        'SELECTION_EXAMPLE':selection_example,'H60_PRECEDING_FAILURES':str(preceding_failures),
        'RAM_STATUS':'\n'.join(statuses),
        'OLD_H60_DENSE_US':f"{float(device[60]['dense_mean_us']):.3f}",
        'OLD_H60_CSR_US':f"{float(device[60]['csr_mean_us']):.3f}",
        'OLD_H60_REDUCTION':f"{-float(device[60]['csr_time_change_percent']):.2f}",
        'OLD_MIN_REDUCTION':f"{min(-float(v['csr_time_change_percent']) for v in device.values()):.2f}",
        'OLD_MAX_REDUCTION':f"{max(-float(v['csr_time_change_percent']) for v in device.values()):.2f}",
        'OLD_TIMING':'\n'.join(f"| {h} | {float(d['dense_mean_us']):.3f} ± {float(d['dense_group_sample_stddev_us']):.4f} | {float(d['csr_mean_us']):.3f} ± {float(d['csr_group_sample_stddev_us']):.4f} | {-float(d['csr_time_change_percent']):.2f}% |" for h,d in device.items()),
    }
    for key,value in replacements.items():report=report.replace('@@'+key+'@@',value)
    assert '@@' not in report and '。' not in report and '、' not in report
    assert 'RAM版' not in report and 'RAM配置版' not in report
    tables=check_numbered_tables(report)
    assert len(tables)==15
    (OUT/'tables.json').write_text(json.dumps({'count':len(tables),'tables':tables},ensure_ascii=False,indent=2)+'\n')
    (OUT/'report.md').write_text(report)
    equation_count=write_equation_record(OUT/'equations.json',report);assert equation_count==17
    shutil.copyfile(HERE/'report_sources/header.tex',OUT/'header.tex')
    common=['pandoc','report.md','--from=markdown-implicit_figures','--standalone','--number-sections','--resource-path=.',
        '--lua-filter='+str(LAYOUT/'caption_layout.lua'),'--lua-filter='+str(LAYOUT/'report_layout.lua'),
        '-V','mainfont=Noto Serif CJK JP','-V','sansfont=Noto Sans CJK JP','-V','monofont=Noto Sans Mono CJK JP',
        '-V','fontsize=10pt','-V','papersize=a4','-V','geometry:margin=22mm','--include-in-header=header.tex']
    word=['--reference-doc='+str(OLD/'word_reference.docx')] if (OLD/'word_reference.docx').exists() else []
    for options in [['--output=report.tex'],['--pdf-engine=xelatex','--output=report.pdf'],word+['--output=report.docx']]:
        result=subprocess.run(common+options,cwd=OUT,capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stderr)
        (OUT/('build_'+options[-1].split('.')[-1]+'.log')).write_text(result.stderr)
    finish_docx(OUT/'report.docx',equation_count)
    paragraph_layout=finish_paragraph_indents(OUT/'report.docx')
    record={'date_japan':report_date,'role':'PHYSICAL_COLOUR_RESULTS_WITH_PC_CROSSCHECK_TARGET_BUILDS_AND_VERIFIED_DEVICE_TIMING',
        'physical_colour_readings_completed':True,'physical_colour_chart_captures':10,
        'physical_colour_conditions':[{'H':h,'format':fmt} for h in [40,60,80,100] for fmt in ['DENSE','CSR']],
        'physical_colour_program':'teacher_fresh_v10.ino',
        'physical_colour_program_scope':'ARCHIVED_SOURCE;BUTTON_SETTINGS_DIFFER_FROM_USER_CONFIRMED_OPERATION',
        'button_operation_confirmation':button_operation,
        'physical_colour_mse_count':80,'physical_colour_source_hashes':colour_sources,
        'physical_colour_MSE_primary_source':'experiment_report_v10/data/physical10_mse_all80.csv',
        'PC_replay_role':'CROSSCHECK_OF_RECEIVED_PHYSICAL_RGB_AND_MSE',
        'next_measurement_task':None,
        'prepared_build_successful_conditions_timed':True,
        'RAM_target_compile_results_available':True,'RAM_target_static_bytes_available':True,
        'RAM_device_execution_measured':True,'verified_H60_target_builds':h60,
        'RAM_device_execution_measured_conditions':measured_conditions,
        'RAM_device_timing_pairs':physical_pairs,'device_log_summary':physical,
        'all8_device_execution_measured':False,
        'all8_device_execution_scope':'CURRENT_MUTABLE_RAM_PROBE_ONLY;ORIGINAL_PHYSICAL_COLOUR_ALL8_CONFIRMED',
        'verified_all8_target_builds':all_builds,'all8_target_builds_checked':True,
        'primary_comparison_hidden_sizes':[40,60,80,100],
        'additional_H50_target_build':h50,
        'additional_H50_physical_execution':'PASS_RECEIVED_DEVICE_LOG',
        'additional_H50_device_measurement':h50_run,
        'all17_equations_explained_in_prose':explained,
        'report_paragraph_layout':paragraph_layout,
        'section_first_paragraph_indented':True,
        'all_tables_numbered_and_captioned':True,'table_count':len(tables),
        'table_numbering_record':'tables.json',
        'appendix_tables_numbered':[12,13,14,15],
        'table6_used_in_results_discussion':True,
        'reference_timing_table_number':12,
        'reference_timing_table_used_in_results_discussion':True,
        'introduction_and_ending_have_no_subsections':True,
        'experiment_workflow_and_training_data_figures':method_figures,
        'threshold_selection_explanation_audit':selection_trace,
        'discussion_located_with_results':True,
        'program_and_recording_workflow_explained':True,
        'compiler_static_RAM_totals_available':True,'runtime_RAM_peak_measured':False,'RAM_device_timing_measured':True,
        'h100_dense_capacity_result':'ACTUAL_LINK_ERROR_RAM_CAPACITY;MODEL_ARRAY_ONLY_ALSO_EXCEEDS_32768_BYTES',
        'old_device_times':'REFERENCE_ONLY_NOT_RELABELED_AS_RAM_TIMES',
        'all80_MSE_from_RAM_code_PC_replay_match_old_received_PPM':True,
        'instructor_reference_correction':correction,
        'old_report_files_unchanged':original_report,
        'source_files':{str(p.relative_to(ROOT)):sha(p) for p in [HERE/'pc_replay_mse_all80.csv',HERE/'pc_replay_mse_summary.csv',HERE/'host_verification.json',HERE/'ram_probe_v11/ram_probe_v11.ino',HERE/'ram_probe_v11/ram_model_v11.h',correction_path]}}
    assert original_report=={name:sha(OLD/name) for name in original_report}
    (OUT/'verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    (OUT/'README.md').write_text('''# 実験報告書

[PDF](report.pdf) ／ [Word](report.docx) ／ [本文](report.md)

「はじめに」「おわりに」は節分けせず，背景・目的・結果を文章でつないでいます．比較条件は実験方法へ移し，考察は各結果と同じ章に配置しました．[実験のフローチャート](figures/experiment_flow.pdf)と，[実際の学習CSVから描いた学習データの図](figures/training_data.pdf)を本文に追加しています．

[口頭説明用PDF](../explanation/oral_guide.pdf)は，使用プログラム・操作・記録方法・式・コード・結果を38項目で説明する39ページの資料です．本文にも式17個の計算目的と記号の意味，元ログの保存・検算方法を追記しました．

色の読取は実機で9色×10回行い，全8条件のRGBと80MSEを取得済みです．表7・8と図7はこの実測結果を集計し，PCでの再計算を照合として残しています．モデル配列の容量手計算と全8条件のボード向けビルド結果も反映しました．DenseはH40が成功，H60・80・100がRAM容量・配置の問題でリンク失敗となりました．CSRは全4次元で成功しました．[全8条件の結果と元ログ](../target_builds/full8/README.md)を保存しています．[受領した実機ログ](../device_measurements/README.md)からRAM配置・出力一致・速度を確認し，同じHの両方式がそろわない時間も表11へ単独で掲載しています．表12は以前の構成の参考値です．

教授から指定された60次元を実際に試し，DenseのRAM領域重複エラーをクリーンビルドでも再現しました．[元ログと結果](../target_builds/h60/README.md)を保持しています．CSRはコンパイル成功です．結果は今回のクラウド上の環境に対する確認であり，全ての環境で同じ搭載限界になるとは断定しません．

読取専用配列を用いた計測の速度値は参考として区別しています．元の10回の入力・重み・閾値・MSEは変更していません．コードと実機取得手順は [実装の案内](../README.md)，照合用のPC再計算は [80条件CSV](../pc_replay_mse_all80.csv) と [集計CSV](../pc_replay_mse_summary.csv)，確認範囲は [verification.json](verification.json) にあります．

主比較のビルド成功5条件と，追加の50次元Denseの計6条件は，実機のRAM配置・出力・速度のログを受領・検算済みです．[測定状況](../local_checks/SPEED_ONLY.md)を更新しました．最大スタック量や未知色への性能は未測定の範囲として保持し，今回の追加測定の対象にはしません．
追加の50次元Denseは，学習初期値が異なるため主比較の速度表へ混ぜず，4.3節と[確認記録](../h50/README.md)へ実機結果を記載しています．
''')
    print('Built report PDF/Word with17 equations,verified80 PC-replay MSEs,and verified H40 Dense/CSR physical timing.')


if __name__=='__main__':build()

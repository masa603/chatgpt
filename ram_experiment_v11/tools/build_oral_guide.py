"""Create an A5 oral guide matching the current report without changing measurements."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

from device_results import load_device_results,timing_condition_text,timing_table_rows,unpaired_timing_note

import fitz

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
OLD=ROOT/'experiment_report_v10'
REPORT=HERE/'report'
sys.path.insert(0,str(ROOT/'archive/teacher_result_v10'))
from build_explanation_guide import function,mse_text,read_rows,sha


def tokens(code):return re.sub(r'\s+','',re.sub(r'//[^\n]*','',code))


def build():
    protected=[REPORT/name for name in ['report.pdf','report.md','report.docx','report.tex','equations.json','verification.json']]
    protected += [HERE/name for name in ['pc_replay_mse_all80.csv','pc_replay_mse_summary.csv','host_verification.json','reference/instructor_correction.json']]
    protected += [p for p in (HERE/'ram_probe_v11').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    protected += [p for p in (HERE/'h50').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    protected += [p for p in (HERE/'device_measurements').rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    record=json.loads((REPORT/'verification.json').read_text())
    assert record['RAM_target_compile_results_available']
    assert record['RAM_device_execution_measured'] and record['RAM_device_timing_measured']
    physical,all_physical_runs,all_physical_pairs=load_device_results(HERE)
    physical_runs={k:v for k,v in all_physical_runs.items() if k[0] in [40,60,80,100]}
    physical_pairs=[p for p in all_physical_pairs if p['H'] in [40,60,80,100]]
    h50_run=all_physical_runs[50,'DENSE']
    pair40=next(p for p in physical_pairs if p['H']==40)
    stats={(int(r['H']),r['format']):r for r in read_rows(OLD/'data/physical10_mse_summary.csv')}
    reads={(int(r['capture_counter']),int(r['H']),r['format']):r for r in read_rows(OLD/'data/physical10_mse_all80.csv')}
    assert len(stats)==8 and len(reads)==80
    metadata=json.loads((HERE/'ram_probe_v11/conditions.json').read_text())
    capacities={(c['H'],c['format']):c['model_array_bytes'] for c in metadata['conditions']}
    selections={h:json.loads((OLD/f'source_snapshot/teacher_result_v10/selection/h{h}/summary.json').read_text()) for h in [40,60,80,100]}
    h50=json.loads((HERE/'h50/target_build_summary.json').read_text())
    h50_stats=read_rows(HERE/'h50/pc_replay_summary.csv')[0]
    h60=json.loads((HERE/'target_builds/h60/summary.json').read_text())
    h60_conditions={c['format']:c for c in h60['conditions']}
    all_builds=json.loads((HERE/'target_builds/full8/summary.json').read_text())
    target_conditions={(c['H'],c['format']):c for c in all_builds['conditions']}
    assert len(target_conditions)==8 and record['all8_target_builds_checked']
    assert h60_conditions['DENSE']['status']=='LINK_ERROR_RAM_LAYOUT_OVERLAP'
    assert h60_conditions['CSR']['status']=='PASS'
    assert h50['Arduino_target_compile']=='PASS' and h50['Arduino_execution_status']=='NOT_RUN'
    correction=json.loads((HERE/'reference/instructor_correction.json').read_text())
    assert correction['scope']=='TEACHING_REFERENCE_EXAMPLE; NOT_STUDENT_DEVICE_MEASUREMENTS'
    for field in ['runs_at_H','compile_fails_at_H']:
        assert record['instructor_reference_correction']['corrected_reference'][field]==correction['corrected_reference'][field]
    paths={
        'inference':HERE/'ram_probe_v11/ram_probe_v11.ino',
        'header':HERE/'ram_probe_v11/ram_model_v11.h',
        'scanner':OLD/'code/teacher_fresh_v10/teacher_fresh_v10.ino',
        'trainer':OLD/'source_snapshot/teacher_result_v10/train.py',
        'row_weights':OLD/'source_snapshot/teacher_result_v10/data_weights.py',
        'threshold_selector':OLD/'source_snapshot/teacher_result_v10/select_compression.py',
        'threshold_finalizer':OLD/'source_snapshot/teacher_result_v10/finalize_compression.py',
        'threshold_selection_trace':REPORT/'threshold_selection_trace.json',
        'capture_recorder':OLD/'source_snapshot/teacher_result_v10/record_fresh_capture.py',
        'comparison_scanner':OLD/'code/teacher_compare_v10/teacher_compare_v10.ino',
        'original_memory_probe':OLD/'code/memory_probe_v10/memory_probe_v10.ino',
        'package_verifier':OLD/'verify_package.py',
        'current_host_verifier':HERE/'tools/verify_host.py',
        'H50_build_summary':HERE/'h50/target_build_summary.json',
        'H50_replay_summary':HERE/'h50/pc_replay_summary.csv',
        'H60_target_build_summary':HERE/'target_builds/h60/summary.json',
        'all8_target_build_summary':HERE/'target_builds/full8/summary.json',
        'received_device_summary':HERE/'device_measurements/summary.json',
        'original_physical_colour_MSEs':OLD/'data/physical10_mse_all80.csv',
        'original_physical_colour_summary':OLD/'data/physical10_mse_summary.csv',
    }
    inference,scanner,trainer=[paths[n].read_text() for n in ['inference','scanner','trainer']]
    start=inference.index('    float value=m.b1[r];')
    dense=textwrap.dedent(inference[start:inference.index('\n  }',start)])
    normalize='''float range = whiteValue - blackValue;
float result =
  (value - blackValue) / range;'''
    for line in normalize.split(';'):
        if line.strip():assert tokens(line+';') in tokens(function(scanner,'float normalizeInput('))
    train_flow='''optimizer.zero_grad(); prediction=model(ax)
# この間に次ページの損失を計算する
assert torch.isfinite(loss)
loss.backward(); optimizer.step(); schedule.step()'''
    assert tokens(train_flow.splitlines()[0]) in tokens(trainer)
    assert tokens('assert torch.isfinite(loss);loss.backward();optimizer.step();schedule.step()') in tokens(trainer)
    loss_rows='''loss_rows = F.smooth_l1_loss(
    prediction, ty,
    beta=.05, reduction='none'
).mean(1)'''
    assert tokens(loss_rows) in tokens(trainer)
    full_loss=next(line.strip() for line in trainer.splitlines() if line.strip().startswith('loss='))
    csr='''// 出力の各行を順番に計算する
for (int r=0; r<layer.rows; r++) {
  // バイアスから始める
  float value=layer.bias[r];
  // この行の非ゼロ重みだけを使う
  for (uint16_t k=layer.row[r];
       k<layer.row[r+1]; k++)
    value += layer.values[k]
           * input[layer.col[k]];
  // 隠れ層だけReLUを使う
  output[r]=(relu && value<0)
          ? 0 : value;
}'''
    actual_csr=function(inference,'void sparseLayer(').split('{',1)[1].rsplit('}',1)[0]
    assert tokens(csr)==tokens(actual_csr)
    timer=textwrap.dedent(function(inference,'RAM_NOINLINE uint32_t timeGroup(').split('{',1)[1].rsplit('}',1)[0]).strip()
    mse_code='''int error=static_cast<int>(pixels[point][c])
  -ram_fixture::target[point][c];
mse+=static_cast<double>(error)*error/27.0;'''
    for line in mse_code.split(';'):
        if line.strip():assert tokens(line+';') in tokens(inference)
    changes=100*(float(stats[60,'CSR']['mean_mse'])/float(stats[60,'DENSE']['mean_mse'])-1)
    threshold_trace=json.loads(paths['threshold_selection_trace'].read_text())
    threshold_case=threshold_trace['conditions']['60']
    threshold_example='\n'.join(
        f"| {float(row['threshold']):.8f} | {int(row['csr_bytes']):,} | {mse_text(row['training9_mse'])} |"
        for row in [threshold_case['previous_rejected'],threshold_case['selected']])
    substitutions={
        'H40_TIME_REDUCTION':f"{pair40['time_reduction_percent']:.2f}",
        'H40_RAM':f"{target_conditions[40,'DENSE']['static_ram_bytes']:,}",
        'CSR_RAM_LIST':'・'.join(f"{target_conditions[h,'CSR']['static_ram_bytes']:,}" for h in [40,60,80,100]),
        'H60_RAM':f"{h60_conditions['CSR']['static_ram_bytes']:,}",
        'H50_FLASH':f"{h50['flash_bytes']:,}",'H50_RAM':f"{h50['static_RAM_bytes']:,}",
        'H50_MODEL_BYTES':f"{h50['model_array_bytes']:,}",
        'H50_MEAN':mse_text(h50_stats['mean_mse']),'H50_PASS':h50_stats['mse_le300_reads'],
        'H50_DEVICE_US':f"{h50_run['mean_us_per_inference']:.3f}",
        'H50_DEVICE_SD':f"{h50_run['sample_sd_of_group_means_us']:.4f}",
        'H50_DEVICE_MSE9':mse_text(h50_run['saved_input9_mse']),
        'DENSE_CODE':dense,'NORMALIZE_CODE':normalize,'TRAIN_FLOW_CODE':train_flow,
        'LOSS_ROWS_CODE':loss_rows,'FULL_LOSS_CODE':full_loss,'CSR_BODY':csr,'TIMER_BODY':timer,'MSE_CODE':mse_code,
        'TAU60':f"{selections[60]['selected']['threshold']:.8f}",
        'H60_MEAN':mse_text(stats[60,'DENSE']['mean_mse']),
        'H60_MEAN_C':mse_text(stats[60,'CSR']['mean_mse']),
        'H60_SD':mse_text(stats[60,'DENSE']['sample_stddev_mse']),
        'H60_FIRST':mse_text(reads[1,60,'DENSE']['mse_from_received_ppm']),
        'H60_SECOND':mse_text(reads[2,60,'DENSE']['mse_from_received_ppm']),
        'H60_MSE_CHANGE':f'{changes:.2f}',
        'SELECTION_EXAMPLE_ORAL':threshold_example,
        'H60_PRECEDING_FAILURES':str(threshold_case['preceding_checked_failures']),
        'TEACHER_RUNS':str(correction['corrected_reference']['runs_at_H']),
        'TEACHER_FAILS':str(correction['corrected_reference']['compile_fails_at_H']),
        'MEAN_TABLE':'\n'.join(f"| {h} | {mse_text(stats[h,'DENSE']['mean_mse'])} | {mse_text(stats[h,'CSR']['mean_mse'])} |" for h in selections),
        'PASS_COUNT_TABLE':'\n'.join(f"| {h} | {stats[h,'DENSE']['reads_with_mse_le300']}/10 | {stats[h,'CSR']['reads_with_mse_le300']}/10 |" for h in selections),
        'VALIDATION_TABLE':'\n'.join(f"| {h} | {mse_text(s['dense_validation_mse'])} | {mse_text(s['selected']['validation_mse'])} |" for h,s in selections.items()),
        'CAPACITY_TABLE':'\n'.join(f"| {h} | {capacities[h,'DENSE']:,} | {capacities[h,'CSR']:,} |" for h in selections),
        'TIME_TABLE':timing_table_rows(physical_runs,physical_pairs,include_sd=False),
        'TIME_CONDITIONS':timing_condition_text(physical_runs),
        'SINGLE_TIMING_NOTES':unpaired_timing_note(physical_runs,physical_pairs),
    }
    body=(HERE/'report_sources/oral_guide.md').read_text()
    for key,value in substitutions.items():body=body.replace('@@'+key+'@@',value)
    assert '@@' not in body
    topics=[int(n) for n in re.findall(r'^# (\d+)　',body,re.M)]
    assert topics==list(range(1,39))
    assert set(range(1,18)).issubset({int(n) for n in re.findall(r'\((\d+)\)',body)})
    assert not re.search(r'RAM(?:配置)?版',body,re.I)
    assert '。' not in body and '、' not in body
    output=HERE/'explanation';output.mkdir(exist_ok=True)
    (output/'oral_guide.md').write_text(body)
    header=r'''\usepackage{setspace,needspace,etoolbox}
\setstretch{1.08}
\XeTeXlinebreaklocale "ja"
\XeTeXlinebreakskip=0pt plus 1pt
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.22em}
\setlength{\footskip}{18pt}
\renewcommand{\arraystretch}{1.08}
\pretocmd{\section}{\Needspace{5\baselineskip}}{}{}
\usepackage{fvextra}
\newcommand{\oralcodefont}{\fontsize{10}{12}\selectfont}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,fontsize=\oralcodefont,commandchars=\\\{\}}
\renewcommand{\CommentTok}[1]{\textcolor[rgb]{0.25,0.25,0.25}{#1}}
\makeatletter
\renewcommand{\maketitle}{\begin{center}\vspace*{-4mm}{\LARGE\bfseries\@title\par}\vspace{3mm}{\normalsize\@date\par}\end{center}}
\makeatother
'''
    (output/'oral_header.tex').write_text(header)
    command=['pandoc','oral_guide.md','--from=markdown-implicit_figures','--standalone','--resource-path=.',
        '-V','documentclass=extarticle','-V','fontsize=14pt','-V','papersize=a5','-V','geometry:margin=12mm',
        '-V','mainfont=Noto Sans CJK JP','-V','sansfont=Noto Sans CJK JP','-V','monofont=Noto Sans Mono CJK JP',
        '--include-in-header=oral_header.tex']
    environment=dict(os.environ,XDG_CACHE_HOME=os.environ.get('XDG_CACHE_HOME','/tmp/current-oral-cache'))
    for options in [['--output=oral_guide.tex'],['--pdf-engine=xelatex','--output=oral_guide.pdf']]:
        result=subprocess.run(command+options,cwd=output,env=environment,capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stderr)
        if options[-1].endswith('.pdf'):(output/'oral_build.log').write_text(result.stderr)
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in protected}
    with fitz.open(output/'oral_guide.pdf') as pdf:
        pages=len(pdf)
        assert len(pdf.get_toc())==len(topics)
        assert pages==len(topics)+1,'Expected one cover and one page per topic;check overflow.'
        assert [entry[2] for entry in pdf.get_toc()]==list(range(2,len(topics)+2))
        assert all(len(page.get_text())>100 for page in pdf)
    verification={
        'date_japan':record['date_japan'],'role':'ORAL_EXPLANATION_OF_CURRENT_REPORT',
        'pages':pages,'topics':len(topics),'format':'A5,14pt body,10pt code,one topic per page',
        'source_report_pdf_sha256':sha(REPORT/'report.pdf'),
        'source_report_md_sha256':sha(REPORT/'report.md'),
        'equations_covered':list(range(1,18)),
        'all8_mean_MSEs_from_verified_PC_replay':True,
        'all8_colour_results_from_received_physical_logs':True,
        'physical_colour_chart_captures':10,
        'PC_replay_role':'CROSSCHECK_OF_RECEIVED_PHYSICAL_RGB_AND_MSE',
        'next_measurement_task':None,
        'prepared_build_successful_conditions_timed':True,
        'Arduino_device_execution_and_timing_received_conditions':physical['completed_conditions'],
        'Arduino_device_timing_pairs':physical_pairs,
        'unmeasured_primary_timing_conditions':[{'H':h,'format':fmt} for h in [40,60,80,100] for fmt in ['DENSE','CSR'] if (h,fmt) not in physical_runs],
        'peak_stack_remains_unmeasured':True,
        'H60_target_builds_verified':h60_conditions,
        'all8_target_builds_verified':True,
        'instructor_reference_is_separate_from_own_measurements':correction['corrected_reference'],
        'version_labels_omitted_from_prose':True,'MSE_display':'TRUNCATE_THIRD_AND_LATER_DECIMALS',
        'code_excerpts_match_used_sources':True,'illustrative_values_labelled':True,
        'programs_commands_and_recording_workflow_covered':True,
        'threshold_selection_reason_and_recorded_example_covered':True,
        'button_operation_confirmation':record['button_operation_confirmation'],
        'user_reported_button_operation_distinguished_from_archived_disabled_setting':True,
        'additional_H50_target_compile':h50['Arduino_target_compile'],
        'additional_H50_physical_execution':'PASS_RECEIVED_DEVICE_LOG',
        'additional_H50_device_measurement':h50_run,
        'protected_report_code_and_measurements_unchanged':before,
        'new_sensor_capture':False,'retraining':False,
        'source_files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths.values()},
    }
    (output/'oral_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    (output/'README.md').write_text('''# 口頭説明用の資料

[口頭説明PDF](oral_guide.pdf)

最新の[実験レポート](../report/report.pdf)の内容を，38項目・39ページで説明するA5の資料です．式17個・使用コード・容量計算・精度に加え，どのプログラムで何を入力・出力し，どうログを保存したかを説明しています．

**操作と記録を聞かれたら33〜36，追加の50次元は37，式を文章で話す練習は38を先に読んでください．** 主比較のビルドは全8条件を確認済みです．主比較の成功5条件の実機計時を27へ反映し，同じHの両方式がそろう場合だけ時間短縮率を算出しました．追加のH50 Denseも実機で確認し，37へ反映しています．ビルド失敗条件の時間と最大スタック量は未測定として保持しています．

原稿は[oral_guide.md](oral_guide.md)，照合記録は[oral_verification.json](oral_verification.json)です．元のレポート・学習済みモデル・測定データは変更していません．保存後は図も含めてオフラインで読めます．

リポジトリのルートで`python3 ram_experiment_v11/tools/build_oral_guide.py`を実行すると再作成できます．Pandoc，XeLaTeX，Noto CJKフォント，PyMuPDFが必要です．
''')
    print(f'Built oral guide:{pages} A5 pages,{len(topics)} topics,17 equations;report and measured data unchanged.')


if __name__=='__main__':build()

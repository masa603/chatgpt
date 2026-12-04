"""Train one genuine H50 Dense model on the existing measured135 rows."""

import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OLD=ROOT/'experiment_report_v10'
sys.path[:0]=[str(ROOT/'archive/teacher_result_v10'),str(ROOT/'archive/retraining')]
from data_weights import arrays,row_weights
from train_current33 import ColorNet,model_arrays,forward_fp32


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def rgb(layers,inputs):
    return np.floor(np.clip(forward_fp32(layers,inputs).astype(float),0,1)*255+.5).astype(int)


def train():
    HERE.mkdir(parents=True,exist_ok=True)
    protocol=HERE/'protocol.json'
    if protocol.exists():raise FileExistsError('H50 fixed run already exists;do not overwrite or select a better test result.')
    data=OLD/'data/training135.csv';reference=OLD/'reference/result.ppm'
    rows=read(data);assert len(rows)==135
    torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    model=ColorNet(50).float()
    settings={'date_japan':'2026-12-04','hidden_size':50,'format':'DENSE_FP32',
        'network':'3-50-50-3','training_rows':135,'seed':42,'updates':40000,
        'initialization':'FRESH_PYTORCH_SEED42;NO_PARENT_H50_CHECKPOINT_EXISTS',
        'comparability':'Existing H40/60/80/100 used pretrained parents;H50 starts from scratch,so MSE differences are not H-only effects.',
        'optimizer':'Adam0.0005->0.000005 cosine','loss':'weighted SmoothL1 beta.05+weights-only L1 1e-6',
        'augmentation':'Same gain/offset training-only rule as frozen final models',
        'training_data_sha256':sha(data),'reference_sha256':sha(reference),
        'training_data_source':'experiment_report_v10/data/training135.csv',
        'torch':torch.__version__,'numpy':np.__version__,
        'new_sensor_captures':0,'evaluation_inputs_used_for_fitting':False,
        'Arduino_compile_status':'PENDING','Arduino_execution_status':'NOT_RUN'}
    protocol.write_text(json.dumps(settings,indent=2)+'\n')
    folder=HERE/'model';folder.mkdir()
    shutil.copyfile(data,HERE/'training135.csv')
    x,y=arrays(rows);tx=torch.from_numpy(x);ty=torch.from_numpy(y/255)
    weights=torch.from_numpy(row_weights(rows,True))
    write(HERE/'sample_weights.csv',[{'sample_id':r['sample_id'],'weight':float(w)} for r,w in zip(rows,weights)])
    neutral=torch.tensor([r['chart_id']=='train_3x3' and r['color_id'] in ['r3c2','r3c3'] for r in rows])[:,None]
    chart=torch.tensor([r['chart_id']=='train_3x3' for r in rows])[:,None]
    distance=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
    contrast=np.sqrt(np.mean(((y[:,None,:]-y[None,:,:])/255)**2,axis=2))>.15
    width=np.minimum(.02,.1*np.where(contrast,distance,np.inf).min(1)).astype(np.float32)
    half=torch.from_numpy(width[:,None])
    optimizer=torch.optim.Adam(model.parameters(),lr=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40000,eta_min=.000005)
    started=time.monotonic();progress=[]
    print('H50 fixed training:40000 updates;fresh initialization;no evaluation-based selection.',flush=True)
    for update in range(1,40001):
        scale=.5+.65*torch.rand((len(rows),1))
        apply=neutral&(torch.rand((len(rows),1))<.3)
        neutral_input=torch.clamp(torch.where(apply,tx*scale,tx),0,1)
        gain=.75+.55*torch.rand_like(tx);offset=(torch.rand_like(tx)*2-1)*half
        augment=chart&(torch.rand((len(rows),1))<.5)
        ax=torch.clamp(torch.where(augment,neutral_input*gain+offset,neutral_input),0,1)
        optimizer.zero_grad();prediction=model(ax)
        loss_rows=F.smooth_l1_loss(prediction,ty,beta=.05,reduction='none').mean(1)
        loss=(loss_rows*weights).sum()/weights.sum()+1e-6*sum(p.abs().sum() for name,p in model.named_parameters() if 'weight' in name)
        assert torch.isfinite(loss);loss.backward();optimizer.step();schedule.step()
        if update%5000==0:
            item={'update':update,'training_loss':float(loss.detach()),'learning_rate':schedule.get_last_lr()[0],
                'elapsed_seconds':time.monotonic()-started}
            progress.append(item);write(HERE/'training_progress.csv',progress)
            print(json.dumps(item),flush=True)
    model.eval();layers=model_arrays(model)
    np.savez(folder/'model_arrays.npz',**{f'{kind}_{i}':v for i,(w,b) in enumerate(layers,1) for kind,v in [('weight',w),('bias',b)]})
    torch.save({'state_dict':model.state_dict(),'hidden_size':50,'seed':42,'updates':40000,
        'initialization':'fresh','training_data_sha256':sha(data)},folder/'checkpoint.pt')
    train_pixels=rgb(layers,x)
    metrics=[{'dataset':'training135','colors':135,'mse':float(np.mean((train_pixels-y)**2)),
        'scope':'TRAINING_REPLAY_PC;NOT_DEVICE_EXECUTION'}]
    write(folder/'training_predictions.csv',[{'sample_id':r['sample_id'],
        **{f'predicted_{c}8':int(train_pixels[i,j]) for j,c in enumerate('rgb')},
        **{f'target_{c}8':int(y[i,j]) for j,c in enumerate('rgb')}} for i,r in enumerate(rows)])
    archived=read(OLD/'data/old_saved_input9.csv')
    hx,hy=arrays(archived);pixels=rgb(layers,hx)
    write(folder/'saved9_predictions.csv',[{'color_id':r['color_id'],
        **{f'input_{c}':r[f'input_{c}'] for c in 'rgb'},
        **{f'predicted_{c}8':int(pixels[i,j]) for j,c in enumerate('rgb')},
        **{f'target_{c}8':int(hy[i,j]) for j,c in enumerate('rgb')}} for i,r in enumerate(archived)])
    metrics.append({'dataset':'archived_real9','colors':9,'mse':float(np.mean((pixels-hy)**2)),
        'scope':'ARCHIVED_INPUT_PC_REPLAY;NOT_NEW_CAPTURE_OR_DEVICE_EXECUTION'})
    replay=[]
    out=HERE/'pc_replay';out.mkdir()
    for path in sorted((OLD/'source_snapshot/teacher_result_v10/fresh_readings').glob('capture_*/inputs.csv')):
        sample=read(path);sx,sy=arrays(sample);pred=rgb(layers,sx)
        capture=int(path.parent.name.split('_')[1]);value=float(np.mean((pred-sy)**2))
        ppm='P3\n3 3\n255\n'+'\n'.join(' '.join(map(str,row.flatten())) for row in pred.reshape(3,3,3))+'\n'
        (out/f'capture_{capture:02}.ppm').write_text(ppm)
        replay.append({'capture':capture,'H':50,'format':'DENSE','colors':9,'mse':value,
            'scope':'ARCHIVED_PHYSICAL_INPUT_PC_REPLAY;NO_NEW_SENSOR_CAPTURE;NOT_DEVICE_EXECUTION'})
    assert len(replay)==10;write(HERE/'pc_replay_mse10.csv',replay)
    values=[r['mse'] for r in replay]
    write(HERE/'pc_replay_summary.csv',[{'H':50,'format':'DENSE','reads':10,'mean_mse':float(np.mean(values)),
        'sample_sd_mse':float(np.std(values,ddof=1)),'min_mse':min(values),'max_mse':max(values),
        'mse_le300_reads':sum(v<=300 for v in values),'scope':'PC_REPLAY_ARCHIVED_INPUTS;NOT_DEVICE_EXECUTION'}])
    write(HERE/'pc_metrics.csv',metrics)
    summary={'training_status':'PASS','updates':40000,'elapsed_seconds':time.monotonic()-started,
        'model_array_bytes':sum(w.nbytes+b.nbytes for w,b in layers),
        'model_arrays_sha256':sha(folder/'model_arrays.npz'),'training_mse_rgb8':metrics[0]['mse'],
        'saved9_mse_rgb8':metrics[1]['mse'],'archived10_mean_mse_rgb8':float(np.mean(values)),
        'Arduino_compile_status':'PENDING','Arduino_execution_status':'NOT_RUN',
        'initialization':'FRESH;NOT_A_CONTINUATION_OF_EXISTING_H40/60/80/100_PARENTS'}
    assert summary['model_array_bytes']==11612
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('H50 training completed:',json.dumps(summary),flush=True)


if __name__=='__main__':train()

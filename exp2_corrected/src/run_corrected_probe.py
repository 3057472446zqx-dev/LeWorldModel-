"""Repeat experiment 2 from the submitted group's cached CLS features.

Use the official frozen projector, split by original episode, and eliminate
identical features across fit/validation/test. No images or labels are generated.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn


SHA = "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd"
SEED = 42
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_member(z, name):
    members = [m for m in z.namelist() if m.rsplit("/", 1)[-1] == name]
    assert len(members) == 1, (name, members)
    return z.read(members[0])


def extract_input(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        with np.load(io.BytesIO(read_member(z, "features.npz"))) as d:
            x, y, t, ep = (d[k].copy() for k in ("features", "positions", "traj_ids", "episode_ids"))
        meta = json.loads(read_member(z, "data_meta.json"))
        old = json.loads(read_member(z, "split_record.json"))
        old_metrics = {"linear": json.loads(read_member(z, "metrics.json")),
                       "mlp": json.loads(read_member(z, "mlp_metrics.json"))}
    assert x.shape == (19614, 192) and y.shape == (19614, 2)
    assert len(np.unique(t)) == 220 and len(np.unique(ep)) == 100
    assert np.isfinite(x).all() and np.isfinite(y).all() and (ep >= 0).all()
    assert all(np.all(ep[t == m['traj_id']] == m['episode_idx']) and
               int((t == m['traj_id']).sum()) == m['n_frames'] for m in meta)
    return x, y, t, ep, meta, old, old_metrics


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(192, 2048), nn.BatchNorm1d(2048),
                                 nn.GELU(), nn.Linear(2048, 192))

    def forward(self, x):
        return self.net(x)


def load_projector(checkpoint, projector_path, out):
    model = Projector()
    if checkpoint is not None:
        if checkpoint.suffix.lower() == ".zip":
            with zipfile.ZipFile(checkpoint) as z:
                data = z.read("checkpoint/weights.pt")
        else:
            data = checkpoint.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert digest == SHA, f"Official checkpoint SHA256 mismatch: {digest}"
        weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        sd = {k.removeprefix("projector."): v for k, v in weights.items() if k.startswith("projector.")}
        torch.save(sd, out / "projector_weights.pt")
        print("Verified official checkpoint SHA256", digest, "projector keys", len(sd), flush=True)
    else:
        sd = torch.load(projector_path, map_location="cpu", weights_only=True)
        print("Loading supplied projector-only checkpoint", flush=True)
    model.load_state_dict(sd, strict=True)
    model.eval().requires_grad_(False)
    return model


def verify_cached_cls(checkpoint, evidence_dir, x, y, t, meta):
    """Check 9 actual frames against the saved CLS vectors using Hugging Face ViT."""
    from transformers import ViTConfig, ViTModel
    if checkpoint.suffix.lower() == '.zip':
        with zipfile.ZipFile(checkpoint) as z:
            data = z.read('checkpoint/weights.pt')
    else:
        data = checkpoint.read_bytes()
    sd = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    model = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                               intermediate_size=768, patch_size=14, image_size=224),
                     add_pooling_layer=False, use_mask_token=False)
    model.load_state_dict({k.removeprefix('encoder.'): v for k, v in sd.items()
                           if k.startswith('encoder.')}, strict=True)
    model.eval().requires_grad_(False)
    frames, saved, labels = [], [], []
    sources = sorted({m['source'] for m in meta})
    for src in sources:
        rec = next(m for m in meta if m['source'] == src)
        path = evidence_dir / (src + '.zip')
        rows = np.flatnonzero(t == rec['traj_id'])
        with zipfile.ZipFile(path) as z:
            suffix=f"/{rec['policy']}/task_{rec['task_id']:02d}_frames.npz"
            candidates = sorted(n for n in z.namelist() if n.endswith(suffix))
            matches = []
            for n in candidates:
                j = json.loads(z.read(n.removesuffix('_frames.npz') + '.json'))
                positions = np.asarray(j['trajectory'])
                if int(j.get('episode_idx', -1)) == rec['episode_idx'] and np.array_equal(y[rows], positions):
                    matches.append(n)
            assert matches, (path, candidates)
            with np.load(io.BytesIO(z.read(matches[0]))) as d:
                fr = d['frames']
            positions = np.asarray(json.loads(z.read(matches[0].removesuffix('_frames.npz') + '.json'))['trajectory'])
        assert len(rows) == len(fr) == len(positions)
        assert np.array_equal(y[rows], positions)
        for i in [0, len(rows)//2, len(rows)-1]:
            frames.append(fr[i]); saved.append(x[rows[i]])
            labels.append({'episode_idx': rec['episode_idx'], 'traj_id': rec['traj_id'], 'frame': i})
    pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()/255.
    mu = torch.tensor([.485,.456,.406]).view(1,3,1,1)
    sigma = torch.tensor([.229,.224,.225]).view(1,3,1,1)
    with torch.inference_mode():
        official_cls = model((pixels-mu)/sigma, interpolate_pos_encoding=True).last_hidden_state[:,0].numpy()
    saved = np.stack(saved)
    cosine = np.sum(official_cls * saved, axis=1) / (np.linalg.norm(official_cls, axis=1)*np.linalg.norm(saved, axis=1))
    diff = official_cls-saved
    result = {'frames':len(frames), 'label_alignment_exact':True, 'min_cosine':float(cosine.min()),
              'mean_cosine':float(cosine.mean()), 'max_abs_diff':float(np.abs(diff).max()),
              'rmse':float(np.sqrt(np.mean(diff**2))), 'samples':labels,
              'note':'Sample comparison only; cached CLS generated by group custom ViT, official projector applied to all cached vectors.'}
    print('Official ViT cache sample check', json.dumps(result), flush=True)
    return result


def row_keys(x):
    return [hashlib.sha256(r.tobytes()).digest() for r in np.ascontiguousarray(x)]


def indices_for_episodes(ep, members):
    return np.flatnonzero(np.isin(ep, list(members)))


def filter_seen(rows, keys, projected_keys, seen_raw, seen_projected):
    return np.asarray([i for i in rows if keys[i] not in seen_raw and projected_keys[i] not in seen_projected], dtype=np.int64)


def split_and_audit(ep, raw, projected, old, t):
    groups = np.unique(ep)
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)
    test_ep = groups[:20]; dev_ep = groups[20:]
    rng = np.random.default_rng(SEED+1)
    rng.shuffle(dev_ep)
    val_ep = dev_ep[:16]; fit_ep = dev_ep[16:]
    keys = row_keys(raw); proj_keys = row_keys(projected)
    fit = indices_for_episodes(ep, fit_ep)
    val_all = indices_for_episodes(ep, val_ep)
    test_all = indices_for_episodes(ep, test_ep)
    seen_raw = {keys[i] for i in fit}; seen_proj = {proj_keys[i] for i in fit}
    val = filter_seen(val_all, keys, proj_keys, seen_raw, seen_proj)
    # Remove exact duplicate test features across the entire original 80% development pool.
    dev_all = np.concatenate([fit, val_all])
    test = filter_seen(test_all, keys, proj_keys, {keys[i] for i in dev_all}, {proj_keys[i] for i in dev_all})
    groups_rows = {'fit':fit, 'val':val, 'test':test}
    for a,b in [('fit','val'), ('fit','test'), ('val','test')]:
        ai,bi=groups_rows[a],groups_rows[b]
        assert not set(ep[ai]) & set(ep[bi])
        assert not {keys[i] for i in ai} & {keys[i] for i in bi}
        assert not {proj_keys[i] for i in ai} & {proj_keys[i] for i in bi}
    old_test = np.isin(t, [m['traj_id'] for m in old if m['split']=='test'])
    old_fit = ~old_test
    old_shared = set(ep[old_test]) & set(ep[old_fit])
    old_keyset = {keys[i] for i in np.flatnonzero(old_fit)}
    audit = {
        'split_seed_test':SEED,'split_seed_val':SEED+1, 'split_unit':'original episode_idx',
        'original':{'frames':len(raw),'trajectories':int(len(np.unique(t))),'original_episodes':int(len(np.unique(ep))),
                    'train_frames':int(old_fit.sum()),'test_frames':int(old_test.sum()),
                    'test_episode_count':len(set(ep[old_test])), 'episode_overlap':len(old_shared),
                    'test_rows_with_shared_episode':int(np.isin(ep[old_test], list(old_shared)).sum()),
                    'test_rows_exact_duplicate_cls':sum(keys[i] in old_keyset for i in np.flatnonzero(old_test))},
        'corrected':{'requested_episode_counts':{'fit':len(fit_ep),'val':len(val_ep),'test':len(test_ep)},
                     'pre_dedup_frame_counts':{'fit':len(fit),'val':len(val_all),'test':len(test_all)},
                     'frame_counts':{k:len(v) for k,v in groups_rows.items()},
                     'episode_counts':{k:len(set(ep[v])) for k,v in groups_rows.items()},
                     'trajectory_counts':{k:len(set(t[v])) for k,v in groups_rows.items()},
                     'excluded_val_duplicates':len(val_all)-len(val), 'excluded_test_duplicates':len(test_all)-len(test),
                     'train_test_episode_overlap':0,'train_test_exact_cls_overlap':0,'train_test_exact_projection_overlap':0,
                     'episode_ids':{k:sorted(int(i) for i in members) for k,members in [('fit',fit_ep),('val',val_ep),('test',test_ep)]},
                     'deduplication':'Validation excludes raw or projected features identical to fit. Test excludes raw or projected features identical to any development frame. Within-group duplicates retained.'}
    }
    print('Split audit', json.dumps(audit, ensure_ascii=False), flush=True)
    return groups_rows, audit, keys, proj_keys, val_all, test_all


def scaler(x):
    return x.mean(0), np.maximum(x.std(0), 1e-8)


def ridge_fit(x,y,alpha):
    xb = np.column_stack([x, np.ones(len(x))]).astype(np.float64)
    a = xb.T @ xb
    a.flat[::a.shape[0]+1] += alpha
    a[-1,-1] -= alpha
    return np.linalg.solve(a, xb.T @ y)


def predict_linear(x,w):
    return np.column_stack([x,np.ones(len(x))]) @ w


def ridge_cv(x,y,ep,dev,keys,pkeys):
    unique = np.unique(ep[dev]); np.random.default_rng(SEED).shuffle(unique)
    folds = np.array_split(unique, 5); scores = {a:[] for a in LAMBDAS}; detail=[]
    for i, f in enumerate(folds):
        isval = np.isin(ep[dev], f); foldfit=dev[~isval]; foldval0=dev[isval]
        foldval=filter_seen(foldval0,keys,pkeys,{keys[j] for j in foldfit},{pkeys[j] for j in foldfit})
        mu,sd=scaler(x[foldfit]); a=(x[foldfit]-mu)/sd; b=(x[foldval]-mu)/sd
        assert not set(ep[foldfit]) & set(ep[foldval]); assert len(foldval)>0
        for alpha in LAMBDAS:
            pred=predict_linear(b,ridge_fit(a,y[foldfit],alpha)); scores[alpha].append(float(np.mean((pred-y[foldval])**2)))
        detail.append({'fold':i+1,'fit_episodes':len(set(ep[foldfit])),'val_episodes':len(set(ep[foldval])),
                       'val_frames':len(foldval),'duplicate_frames_excluded':len(foldval0)-len(foldval)})
    mean={str(a):float(np.mean(s)) for a,s in scores.items()}; best=min(LAMBDAS,key=lambda a:mean[str(a)])
    return best,mean,detail


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(192,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2))

    def forward(self,x):
        return self.net(x)


def train_mlp(x,y,fit,val,test,out):
    torch.manual_seed(SEED)
    xmu,xsd=scaler(x[fit]); ymu,ysd=scaler(y[fit])
    xx=torch.from_numpy(((x-xmu)/xsd).astype(np.float32)); yy=torch.from_numpy(((y-ymu)/ysd).astype(np.float32))
    model=MLP(); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    it=torch.from_numpy(fit); iv=torch.from_numpy(val)
    logs=[]; best=float('inf'); state=None; best_epoch=0
    for epoch in range(1,121):
        model.train(); total=0.
        for b in it[torch.randperm(len(it))].split(256):
            opt.zero_grad(set_to_none=True); loss=(model(xx[b])-yy[b]).square().mean(); loss.backward(); opt.step()
            total+=float(loss.detach())*len(b)
        model.eval()
        with torch.inference_mode(): v=float((model(xx[iv])-yy[iv]).square().mean())
        logs.append({'epoch':epoch,'train_mse_std':total/len(it),'val_mse_std':v})
        if v<best:
            best=v; best_epoch=epoch; state={k:w.detach().clone() for k,w in model.state_dict().items()}
        if epoch==1 or epoch%10==0: print(f'MLP epoch {epoch}/120 train {total/len(it):.8f} val {v:.8f} best {best:.8f}',flush=True)
    model.load_state_dict(state,strict=True); model.eval()
    torch.save(state,out/'mlp_weights.pt'); np.savez(out/'mlp_scalers.npz',x_mean=xmu,x_std=xsd,y_mean=ymu,y_std=ysd)
    write_json(out/'mlp_train_log.json',logs)
    with torch.inference_mode(): yp=model(xx[torch.from_numpy(test)]).numpy()*ysd+ymu
    return yp,{'epochs':120,'best_epoch':best_epoch,'best_val_mse_std':best,'batch_size':256,'lr':.001,'weight_decay':.0001,
               'optimizer':'Adam','hidden_layers':[256,256],'seed':SEED}


def metrics(y,p,std):
    e=p-y; mse=(e/std)**2; distance=np.linalg.norm(e,axis=1)
    corr=[float(np.corrcoef(y[:,i],p[:,i])[0,1]) if np.std(p[:,i])>1e-8 else None for i in range(2)]
    rm=float(np.sqrt(np.mean(e**2)))
    return {'pearson_r_x':corr[0],'pearson_r_y':corr[1],
            'pearson_r_mean':float(np.mean(corr)) if all(r is not None for r in corr) else None,
            'pearson_r_flat':float(np.corrcoef(y.ravel(),p.ravel())[0,1]) if all(r is not None for r in corr) else None,
            'mse_pixel':float(np.mean(e**2)),'rmse_pixel':rm,'mse_norm224':float(np.mean((e/224.)**2)),
            'mse_standardized':float(mse.mean()),'mse_std_across_frames':float(mse.mean(axis=1).std(ddof=1)),
            'mean_distance_pixel':float(distance.mean()),'r2_mean':float(np.mean(1-np.sum(e**2,axis=0)/np.sum((y-y.mean(0))**2,axis=0)))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--original',type=Path,required=True); p.add_argument('--checkpoint',type=Path)
    p.add_argument('--projector',type=Path); p.add_argument('--evidence-dir',type=Path)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--threads',type=int,default=4)
    args=p.parse_args(); assert (args.checkpoint is None)!=(args.projector is None)
    out=args.output; out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    start=time.monotonic(); x,y,t,ep,meta,old,old_metrics=extract_input(args.original)
    write_json(out/'prior_metrics.json',old_metrics)
    projector=load_projector(args.checkpoint,args.projector,out)
    if args.evidence_dir and args.checkpoint:
        parity=verify_cached_cls(args.checkpoint,args.evidence_dir,x,y,t,meta)
        write_json(out/'cache_validation.json',parity)
    with torch.inference_mode():
        projected=np.concatenate([projector(torch.from_numpy(chunk.astype(np.float32))).numpy() for chunk in np.array_split(x,40)])
    assert projected.shape==x.shape and np.isfinite(projected).all()
    np.savez_compressed(out/'projected_features.npz',features=projected,positions=y,traj_ids=t,episode_ids=ep)
    groups,audit,keys,pkeys,val_all,test_all=split_and_audit(ep,x,projected,old,t)
    write_json(out/'split_audit.json',audit)
    fit,val,test=(groups[k] for k in ('fit','val','test')); dev=np.sort(np.concatenate([fit,val]))
    split=np.full(len(ep),'excluded',dtype='<U10'); split[fit]='fit';split[val]='val';split[test]='test'
    with (out/'split_record.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['row_index','traj_id','episode_idx','split'])
        w.writerows((i,int(t[i]),int(ep[i]),split[i]) for i in range(len(split)))
    print('Projection and split complete',len(fit),len(val),len(test),'seconds',time.monotonic()-start,flush=True)
    x64=projected.astype(np.float64)
    alpha,cv,folds=ridge_cv(x64,y,ep,dev,keys,pkeys)
    mx,sx=scaler(x64[dev]); ym,ys=scaler(y[dev]); xtr=(x64[dev]-mx)/sx; xte=(x64[test]-mx)/sx
    ols=np.linalg.lstsq(np.column_stack([xtr,np.ones(len(xtr))]),y[dev],rcond=None)[0]
    ridge=ridge_fit(xtr,y[dev],alpha)
    np.savez(out/'linear_models.npz',ols=ols,ridge=ridge,feature_mean=mx,feature_std=sx,label_scale=ys)
    print('Ridge CV selected',alpha,'scores',cv,flush=True)
    pred={'Mean':np.broadcast_to(ym,y[test].shape).copy(),'Linear':predict_linear(xte,ols),'Ridge':predict_linear(xte,ridge)}
    pred['MLP'],mlp_info=train_mlp(projected,y,fit,val,test,out)
    scores={name:metrics(y[test],v,ys) for name,v in pred.items()}
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['row_index','traj_id','episode_idx','true_x','true_y']+[f'{a}_{b}' for a in pred for b in ('x','y')])
        for j,i in enumerate(test): w.writerow([int(i),int(t[i]),int(ep[i]),*map(float,y[i]),*[float(q) for a in pred for q in pred[a][j]]])
    result={'protocol':'Official projector on cached CLS; group by original episode; remove exact cross-split duplicates',
            'paper':{'Linear':{'pearson_r':.996,'mse':.008,'mse_sd':.018},'MLP':{'pearson_r':1.,'mse':0.,'mse_sd':0.}},
            'scores':scores,'ridge':{'selected_alpha':alpha,'cv_mse_pixel':cv,'folds':folds},'mlp':mlp_info,
            'test_count':len(test),'fit_count':len(fit),'val_count':len(val),'linear_train_count':len(dev),
            'label_metric_scale':'shared standard deviation of development labels, excluding test; paper normalization unspecified',
            'projector':{'official_full_checkpoint_sha256':SHA,'architecture':'192-2048-BatchNorm-GELU-192','parameters':sum(v.numel() for v in projector.parameters()),'weights_source':'Official published weights' if args.checkpoint else 'Supplied projector-only file'},
            'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':'CPU','threads':args.threads,'elapsed_seconds':time.monotonic()-start}}
    write_json(out/'corrected_metrics.json',result)
    print('COMPLETE',json.dumps(scores,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

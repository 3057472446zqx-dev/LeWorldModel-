"""Frozen LeWM position readout, using losslessly exported official TwoRoom frames."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers import ViTConfig, ViTModel
import transformers


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


class Projector(nn.Module):
    """Exact projector structure from the published stable-worldmodel LeWM MLP."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class FrozenEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        enc = config["encoder"]
        assert enc["size"] == "tiny" and enc["patch_size"] == 14 and enc["image_size"] == 224
        # stable_pretraining.backbone.utils.vit_hf("tiny", pretrained=False).
        self.encoder = ViTModel(
            ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                      intermediate_size=768, image_size=enc["image_size"], patch_size=enc["patch_size"]),
            add_pooling_layer=False, use_mask_token=False
        )
        cfg = config["projector"]
        self.projector = Projector(cfg["input_dim"], cfg["hidden_dim"], cfg["output_dim"])

    def forward(self, x):
        return self.projector(self.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0])


def inspect_sample(z):
    manifest = list(csv.DictReader(io.StringIO(z.read("manifest.csv").decode("utf-8"))))
    for x in manifest:
        for k in ["dataset_row", "episode_idx", "step_idx"]:
            x[k] = int(x[k])
        for k in ["x_pixel", "y_pixel"]:
            x[k] = float(x[k])
    provenance = json.loads(z.read("data_provenance.json"))
    for protocol, sizes in [("episode_split", {"train":5600, "val":1200, "test":1200}),
                             ("frame_split", {"train":2880, "val":320, "test":800})]:
        groups = {}
        for part, n in sizes.items():
            group = [x for x in manifest if x["protocol"] == protocol and x["split"] == part]
            assert len(group) == n
            groups[part] = group
        for a, b in [("train","val"),("train","test"),("val","test")]:
            assert not set(x["dataset_row"] for x in groups[a]) & set(x["dataset_row"] for x in groups[b])
            if protocol == "episode_split":
                assert not set(x["episode_idx"] for x in groups[a]) & set(x["episode_idx"] for x in groups[b])
    ids = sorted({r["dataset_row"] for r in manifest})
    assert len(ids) == provenance["unique_frames"]
    assert {f"frames/{row}.png" for row in ids}.issubset(z.namelist())
    return manifest, np.asarray(ids, dtype=np.int64), provenance


def extract(z, ids, provenance, output, batch_size):
    checkpoint = z.read("checkpoint/weights.pt")
    digest = sha256_bytes(checkpoint)
    assert provenance["checkpoint_sha256"] == digest
    cfg = json.loads(z.read("checkpoint/config.json"))
    model = FrozenEncoder(cfg)
    weights = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    # Only these modules are used in LeWM.encode. Check every loaded parameter/buffer strictly.
    encoder_weights = {k: v for k, v in weights.items() if k.startswith("encoder.") or k.startswith("projector.")}
    model.load_state_dict(encoder_weights, strict=True)
    model.eval().requires_grad_(False)
    print("Verified checkpoint SHA256",digest,"encoder/projector keys", len(encoder_weights),
          "parameters",sum(p.numel() for p in model.parameters()),flush=True)
    ckpt_path = output/"encoder_metadata.json"
    write_json(ckpt_path, {"checkpoint_sha256":digest,"loaded_key_count":len(encoder_weights),
                           "encoder_projector_parameters":sum(p.numel() for p in model.parameters()),
                           "full_checkpoint_keys":len(weights),"embedding_dim":192,
                           "checkpoint_config":cfg,"preprocessing":"uint8/255, ImageNet mean/std, 224x224",
                           "device":"cpu","torch":torch.__version__,"transformers":transformers.__version__,
                           "python":platform.python_version(),"threads":torch.get_num_threads()})
    del weights, encoder_weights, checkpoint
    mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
    std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
    progress_path=output/"embedding_progress.json"
    array_path=output/"embeddings.npy"
    row_path=output/"embedding_rows.npy"
    done=0
    if progress_path.exists():
        progress=json.loads(progress_path.read_text())
        assert progress["sha256"]==digest and np.array_equal(np.load(row_path), ids)
        done=progress["completed"]
        features=np.lib.format.open_memmap(array_path,mode="r+")
        assert features.shape==(len(ids),192) and 0<=done<=len(ids)
    else:
        np.save(row_path,ids)
        features=np.lib.format.open_memmap(array_path,mode="w+",dtype=np.float32,shape=(len(ids),192))
    t0=time.monotonic()
    prev_done=done
    with torch.inference_mode():
        for k in range(done,len(ids),batch_size):
            batch=ids[k:k+batch_size]
            pixels=np.stack([np.asarray(Image.open(io.BytesIO(z.read(f"frames/{int(i)}.png"))).convert("RGB")) for i in batch])
            assert pixels.shape==(len(batch),224,224,3)
            x=torch.from_numpy(pixels).permute(0,3,1,2).float().div_(255)
            embed=model((x-mean)/std).detach().numpy()
            assert embed.shape==(len(batch),192) and np.isfinite(embed).all()
            features[k:k+len(batch)]=embed
            last=k+len(batch)
            if k==done or last==len(ids) or last//256!=k//256:
                features.flush()
                write_json(progress_path,{"sha256":digest,"completed":last,"total":len(ids)})
                elapsed=time.monotonic()-t0
                print(f"EMBED {last}/{len(ids)} elapsed={elapsed:.1f}s rate={(last-prev_done)/max(elapsed,0.01):.1f} frames/s",flush=True)
    features.flush()
    assert np.isfinite(features).all()
    return np.asarray(features)


def standardize(train,x):
    mu=train.mean(axis=0)
    scale=train.std(axis=0)
    scale=np.where(scale>1e-8,scale,1.0)
    return (x-mu)/scale,mu,scale


def metric(y, pred, mu, scale):
    err=pred-y
    norm=(err/scale)**2
    loss=norm.mean(axis=1)
    r=[]
    for j in range(2):
        r.append(float(np.corrcoef(y[:,j],pred[:,j])[0,1]) if pred[:,j].std()>1e-8 else None)
    r_mean=float(np.mean(r)) if all(x is not None for x in r) else None
    total_ss=np.sum((y-y.mean(axis=0))**2,axis=0)
    r2=float(np.mean(1-np.sum(err**2,axis=0)/total_ss))
    euclidean=np.linalg.norm(err,axis=1)
    return {
        "n":len(y),"mse_z":float(loss.mean()),"mse_z_std":float(loss.std(ddof=1)),
        "mse_pixel":float((err**2).mean()),"rmse_pixel":float(np.sqrt((err**2).mean())),
        "pearson_x":r[0],"pearson_y":r[1],"pearson_mean":r_mean,"r2_mean":r2,
        "mean_euclidean_pixel":float(euclidean.mean()),
        "median_euclidean_pixel":float(np.median(euclidean)),
        "p90_euclidean_pixel":float(np.quantile(euclidean,.9)),
    }


def fit_linear(x,y,alpha):
    x64=np.column_stack([np.ones(len(x)),x]).astype(np.float64)
    if alpha==0:
        return np.linalg.lstsq(x64,y.astype(np.float64),rcond=None)[0]
    penalty=np.eye(x64.shape[1])*alpha
    penalty[0,0]=0
    return np.linalg.solve(x64.T@x64+penalty,x64.T@y)


def linear_predict(x,coef):
    return np.column_stack([np.ones(len(x)),x])@coef


def make_mlp():
    return nn.Sequential(nn.Linear(192,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,2))


def train_mlp(xtrain,ytrain,xval,yval,seed,log,output):
    torch.manual_seed(seed)
    model=make_mlp()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-5)
    x=torch.from_numpy(xtrain.astype(np.float32)); y=torch.from_numpy(ytrain.astype(np.float32))
    xv=torch.from_numpy(xval.astype(np.float32)); yv=torch.from_numpy(yval.astype(np.float32))
    gen=torch.Generator().manual_seed(seed)
    best=float("inf"); best_state=None; best_epoch=0; patience=18
    for epoch in range(1,151):
        model.train()
        squared=0.0
        for inds in torch.randperm(len(x),generator=gen).split(256):
            optimizer.zero_grad(set_to_none=True)
            pred=model(x[inds]); loss=(pred-y[inds]).square().mean()
            loss.backward(); optimizer.step(); squared+=loss.item()*len(inds)
        model.eval()
        with torch.inference_mode():
            vloss=float((model(xv)-yv).square().mean())
        log.writerow([epoch,squared/len(x),vloss])
        if vloss<best-1e-7:
            best=vloss
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch=epoch
        if epoch%10==0 or epoch==1:
            print(f"MLP seed={seed} epoch={epoch} train={squared/len(x):.7f} val={vloss:.7f} best={best:.7f}",flush=True)
        if epoch-best_epoch>=patience:
            break
    model.load_state_dict(best_state,strict=True)
    model.eval()
    torch.save(best_state,output)
    return model,best_epoch,epoch,best


def split_data(manifest, ids, emb, protocol):
    index={int(row):i for i,row in enumerate(ids)}
    data={}
    for split in ("train","val","test"):
        meta=[x for x in manifest if x["protocol"]==protocol and x["split"]==split]
        idx=[index[x["dataset_row"]] for x in meta]
        x=emb[idx]
        y=np.asarray([[r["x_pixel"],r["y_pixel"]] for r in meta])
        data[split]=(x,y,meta)
    return data


def run_probes(manifest, ids, emb, output):
    all_metrics={}
    predictions=[]
    # Set a smaller thread count for the narrow matrix problem.
    torch.set_num_threads(min(torch.get_num_threads(),4))
    for protocol,seed in [("episode_split",4201),("frame_split",4301)]:
        print("PROBE",protocol,flush=True)
        data=split_data(manifest,ids,emb,protocol)
        xtrain,ytrain,_=data["train"]; xval,yval,_=data["val"]; xtest,ytest,meta=data["test"]
        xtr,xmu,xscale=standardize(xtrain,xtrain)
        ytr,ymu,yscale=standardize(ytrain,ytrain)
        xva=(xval-xmu)/xscale; yva=(yval-ymu)/yscale
        xte=(xtest-xmu)/xscale
        d=output/protocol; d.mkdir(exist_ok=True)
        np.savez(d/"scalers.npz",x_mean=xmu,x_std=xscale,y_mean=ymu,y_std=yscale)
        result={"split_counts":{k:len(v[2]) for k,v in data.items()},
                "split_episode_counts":{k:len({r['episode_idx'] for r in v[2]}) for k,v in data.items()},
                "train_test_episode_overlap":len({r['episode_idx'] for r in data['train'][2]} & {r['episode_idx'] for r in data['test'][2]}),
                "label_mean_pixel":ymu.tolist(),"label_std_pixel":yscale.tolist(),"models":{}}
        preds={"Mean":np.broadcast_to(ymu,ytest.shape).copy()}
        for name,alpha in [("Linear",0),("Ridge",1.0)]:
            coef=fit_linear(xtr,ytr,alpha)
            np.save(d/f"{name.lower()}_coefficients.npy",coef)
            preds[name]=linear_predict(xte,coef)*yscale+ymu
        with (d/"mlp_learning_curve.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["epoch","train_mse_z","val_mse_z"])
            m,best_epoch,last_epoch,best_val=train_mlp(xtr,ytr,xva,yva,seed,writer,d/"mlp_weights.pt")
        with torch.inference_mode():
            preds["MLP"]=m(torch.from_numpy(xte.astype(np.float32))).numpy()*yscale+ymu
        result["mlp_training"]={"seed":seed,"best_epoch":best_epoch,"epochs_run":last_epoch,"best_val_mse_z":best_val,
                                "hidden_layers":[256,128],"optimizer":"AdamW","lr":.001,"weight_decay":.00001,
                                "batch_size":256,"max_epochs":150,"patience":18}
        for name,pred in preds.items():
            result["models"][name]=metric(ytest,pred,ymu,yscale)
            print(protocol,name,json.dumps(result["models"][name]),flush=True)
        for i,record in enumerate(meta):
            row={"protocol":protocol,"dataset_row":record["dataset_row"],"episode_idx":record["episode_idx"],
                 "step_idx":record["step_idx"],"true_x":float(ytest[i,0]),"true_y":float(ytest[i,1])}
            for key,pred in preds.items():
                row[key+"_x"]=float(pred[i,0]);row[key+"_y"]=float(pred[i,1])
            predictions.append(row)
        all_metrics[protocol]=result
        write_json(output/"probe_metrics.json",all_metrics)
    with (output/"test_predictions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    return all_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--threads",type=int,default=8)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    with zipfile.ZipFile(args.sample) as z:
        manifest,ids,provenance=inspect_sample(z)
        (out/"manifest.csv").write_bytes(z.read("manifest.csv"))
        (out/"data_provenance.json").write_bytes(z.read("data_provenance.json"))
        print("SAMPLE",len(manifest),"records",len(ids),"unique images",flush=True)
        emb=extract(z,ids,provenance,out,args.batch_size)
    extraction_seconds=time.monotonic()-start
    results=run_probes(manifest,ids,emb,out)
    write_json(out/"run_summary.json",{"elapsed_seconds":time.monotonic()-start,
                                      "feature_stage_seconds":extraction_seconds,
                                      "embedding_shape":list(emb.shape),"formal_test_records":2000,
                                      "scores":results})
    print("PROBE EXPERIMENT COMPLETE",time.monotonic()-start,flush=True)


if __name__=="__main__":
    main()

import csv, hashlib, io, json, time, zipfile
from pathlib import Path
import h5py, hdf5plugin, numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
SEED=42
source=ROOT/'stablewm/tworoom.h5'
checkpoint=ROOT/'downloads/hf_tworoom'
start=time.monotonic()
with h5py.File(source,'r') as h:
    lens=h['ep_len'][:]; offsets=h['ep_offset'][:]
    rng=np.random.default_rng(SEED)
    episodes=rng.choice(np.flatnonzero(lens>=8),size=1000,replace=False)
    selections=[]
    for i,ep in enumerate(episodes):
        split='train' if i<700 else 'val' if i<850 else 'test'
        frames=rng.choice(int(lens[ep]),size=8,replace=False)
        for row in (offsets[ep]+frames):
            selections.append(('episode_split',split,int(row)))
    rows=np.random.default_rng(43).choice(len(h['proprio']),size=4000,replace=False)
    for i,row in enumerate(rows):
        split='train' if i<2880 else 'val' if i<3200 else 'test'
        selections.append(('frame_split',split,int(row)))
    ids=np.array(sorted(set(x[2] for x in selections)),dtype=np.int64)
    labels=h['proprio'][ids]; ep_col=h['ep_idx'][ids]; st_col=h['step_idx'][ids]
    epmap={int(row):(int(ep),int(st),float(y[0]),float(y[1])) for row,ep,st,y in zip(ids,ep_col,st_col,labels)}
    assert labels.shape==(len(ids),2) and np.isfinite(labels).all()
    manifest=io.StringIO(); w=csv.writer(manifest);w.writerow(['protocol','split','dataset_row','episode_idx','step_idx','x_pixel','y_pixel'])
    for protocol,split,row in selections:
        w.writerow([protocol,split,row,*epmap[row]])
    stats=dict(dataset='quentinll/lewm-tworooms',dataset_rows=len(h['proprio']),dataset_episodes=len(lens),image_shape=list(h['pixels'].shape[1:]),
        primary_episode_seed=42,secondary_frame_seed=43,primary_episodes=1000,frames_per_episode=8,primary_sizes=dict(train=5600,val=1200,test=1200),secondary_sizes=dict(train=2880,val=320,test=800),unique_frames=len(ids),
        checkpoint_sha256=hashlib.sha256((checkpoint/'weights.pt').read_bytes()).hexdigest(),file_format='lossless PNG as stored original uint8 HDF5 frames',split_order='trajectory split before sampling frames; independent uniform frame sample split separately')
    print('DATA',stats,flush=True)
    partial=OUT/'LeWM_Probe_OfficialSample.zip.part'
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_STORED) as z:
        z.writestr('manifest.csv',manifest.getvalue())
        z.writestr('data_provenance.json',json.dumps(stats,indent=2))
        z.write(checkpoint/'config.json','checkpoint/config.json')
        z.write(checkpoint/'weights.pt','checkpoint/weights.pt')
        z.write(OUT/'export_probe_sample.py','export_probe_sample.py')
        for k in range(0,len(ids),32):
            batch=ids[k:k+32]; pixels=h['pixels'][batch]
            for row,im in zip(batch,pixels):
                buf=io.BytesIO(); Image.fromarray(im).save(buf,format='PNG',compress_level=1)
                z.writestr(f'frames/{int(row)}.png',buf.getvalue())
            if k%320==0 or k+len(batch)==len(ids):
                print(f'EXPORTED {k+len(batch)}/{len(ids)} in {time.monotonic()-start:.1f}s',flush=True)
    partial.rename(OUT/'LeWM_Probe_OfficialSample.zip')
print('DONE',time.monotonic()-start,flush=True)

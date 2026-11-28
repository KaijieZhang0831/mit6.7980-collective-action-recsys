"""Prepare MS3/MS4 KuaiRec inputs. Run --prepare on a compute node.

The handoff ZIP already supplies the three caches; --download is for GitHub-only
checkouts or rebuilding from original CSVs. No model fitting occurs here.
"""
import argparse,hashlib,json,os,shutil,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL="https://zenodo.org/records/18164998/files/KuaiRec.zip"
MD5="261550d472c48eff4990fb13c0e5bcf7"
p=argparse.ArgumentParser()
p.add_argument("--download",action="store_true")
p.add_argument("--prepare",action="store_true")
a=p.parse_args()
if not (a.download or a.prepare):p.error("Choose --download and/or --prepare")
os.chdir(ROOT)
base=ROOT/"data/kuairec";base.mkdir(parents=True,exist_ok=True)
if a.download:
    archive=ROOT/"data/downloads/KuaiRec.zip";archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        temp=archive.with_suffix(".zip.partial")
        with urllib.request.urlopen(URL) as src,temp.open("wb") as out:shutil.copyfileobj(src,out)
        temp.replace(archive)
    h=hashlib.md5()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    assert h.hexdigest()==MD5,"Download checksum mismatch"
    with zipfile.ZipFile(archive) as z:
        for name in ["big_matrix.csv","small_matrix.csv","item_categories.csv"]:
            dest=base/name
            if dest.exists():continue
            hits=[x for x in z.namelist() if Path(x).name==name]
            assert len(hits)==1,(name,hits)
            with z.open(hits[0]) as src,dest.open("wb") as out:shutil.copyfileobj(src,out)
    print("Official KuaiRec archive verified and CSVs extracted")
if a.prepare:
    import numpy as np,yaml
    from ms2_run import get_world
    cfg=yaml.safe_load((ROOT/"configs/ms2_kuairec.yaml").read_text())["datasets"]["kuairec"]
    for seed in range(3):
        w=get_world("kuairec",cfg,seed)
        assert w.data.R.shape==(1411,3327)
        assert np.isfinite(w.data.R).all()
        assert w.log.n_events==980071
        print(json.dumps(dict(target_seed=seed,events=w.log.n_events,
              target_log_id=w.target_item_log,group_size=len(w.data.picky_users))))
    print("Inputs ready; no model was trained")

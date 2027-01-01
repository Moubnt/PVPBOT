"""Copy a closed capture video into immutable RPC-sized parts; retain original."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_run_evidence import _name,_closed_status,_fingerprint

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
    rid=_name(a.run_id);source=ROOT/'runs'/rid/'partner';_closed_status(source/'status.json',rid)
    video=source/'review.mp4';original=_fingerprint(video)
    target=ROOT/'runs/evidence_exports'/(rid+'_human_video');target.mkdir(exist_ok=False)
    parts=[]
    with video.open('rb') as stream:
        while data:=stream.read(40*1024*1024):
            name=f'part{len(parts):03d}.bin';(target/name).write_bytes(data)
            parts.append(dict(name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    if original!=_fingerprint(video):raise RuntimeError('closed video changed')
    result=dict(run_id=rid,source=str(video),source_bytes=original['bytes'],source_sha256=original['sha256'],parts=parts)
    (target/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))

if __name__=='__main__':main()

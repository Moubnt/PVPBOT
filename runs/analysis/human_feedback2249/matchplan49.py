"""Precheck two trial profiles in validation-only mode. Never acquires a game lease."""
from pathlib import Path
import json,os,sys,subprocess,hashlib
Y=Path(__file__).resolve().parent
ROOT=Y.parents[2]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def plan():
    blocks=[]
    for i,v in enumerate([2249,2241,2241,2249],1):
        group=f'cmp{v}_block{i}'
        args=['-B','-X','utf8','-m','runs.analysis.human_restart.human','--version',str(v),'--tag',group,'--episodes','3']
        assert '--live' not in args and 0<len(group)<=24
        ck=Y.parent/f'human_restart/v{v}/checkpoint/manifest.json'
        before=sha(ck)
        if not any(b['version']==v for b in blocks):
            out=subprocess.run([sys.executable]+args,cwd=ROOT,capture_output=True,encoding='utf8',timeout=300,check=False)
            (Y/f'profile_{v}_three.log').write_text(out.stdout+out.stderr,encoding='utf8')
            assert not out.returncode and f'Validated profile {v} v{v}_paired' in out.stdout
        assert sha(ck)==before
        blocks.append(dict(ordinal=i,version=v,rounds=3,tag=group,manifest=before,validation_arguments=args))
    result=dict(code=sha(Path(__file__)),live=False,blocks=blocks,total=12,
       purpose='optional ABBA comparison, normal play in the first two games per block, naturally mix in running light on the third. No updates. Score both halves and damage exchange, keep interrupted episodes separate.')
    (Y/'review/trial_plan.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('validated both profiles, no trial started')
if __name__=='__main__':plan()

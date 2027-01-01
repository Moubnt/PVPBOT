from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for script, *args in [['train52','0'],['train52','1'],['sensitivity52'],['choose52'],['replay52']]:
    print('start',script,args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','-u',str(root/(script+'.py')),*args],check=True)

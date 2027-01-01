from base48 import *
import json,time
def core():
    for name in ('base48.py','pool48.py','pool.json','cache48.py'):yield name,sha(T/name)
def cache():
    runtime();lineage()
    model,meta,_=src.get(BASE)
    assert parent_check(model,meta['manifest'])
    behavior()
    d=dataset('pool.json')
    print('loaded',len(d),flush=True)
    result=configure(model.policy,d)
    for info,item in zip(result,d):
        info.update(values=item['ref'].tolist())
    write(T/'reference.json',dict(files=dict(core()),result=result))
    print('reference',len(d),sum(len(t['a'])for t in d),max(x.get('max_behavior_error',0) for x in result))
if __name__=='__main__':cache()

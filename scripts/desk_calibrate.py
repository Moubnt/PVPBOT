"""Compile reviewed recording annotations into an immutable pair of menu recipes."""
import argparse
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk

def crop_frame(source,directory,name):
    import cv2
    from PIL import Image
    video=Path(source['video']).resolve(strict=True)
    frame=source['frame']
    rect=source['rect']
    if type(frame)!=int or frame<0 or len(rect)!=4 or any(type(v)!=int for v in rect):
        raise ValueError('录像帧或识别区域无效')
    reader=cv2.VideoCapture(str(video))
    try:
        reader.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,raw=reader.read()
        if not ok:raise ValueError('录像帧无法解码')
    finally:reader.release()
    image=Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB))
    image.thumbnail((1600,900))
    l,t,r,b=rect
    if not (0<=l<r<=image.width and 0<=t<b<=image.height):raise ValueError('区域超出校准画面')
    sample=image.crop((l,t,r,b))
    if max(hi-lo for lo,hi in sample.getextrema())<25:raise ValueError('区域缺少可辨认特征')
    sample.save(directory/name)
    return {'template':name,'rect':rect,'tolerance':source.get('tolerance',4)}

def compile_recording(annotation):
    spec=desk.read(annotation)
    ids=spec['weapons']
    if len(ids)!=2 or any(i not in desk.weapons() for i in ids):raise ValueError('先在训练台新建并选择武器')
    desk.check_own_weapon(ids[0])
    if spec.get('trainer') and (ids!=[desk.MIRROR]*2 or spec['trainer']!='duel328'):
        raise ValueError('该陪练尚无已核验的训练绑定')
    version=uuid.uuid4().hex
    steps={}
    for role,weapon in zip(('host','peer'),ids):
        directory=desk.LOCAL/'recipes'/version/role
        directory.mkdir(parents=True)
        profile=spec[role]
        recipe={'game_exe':profile['game_exe'],'launcher':profile.get('launcher','desktop_play_mod')}
        recipe.update(calibrated=True,steps={})
        for index,(key,item) in enumerate(profile['steps'].items()):
            step={k:item[k] for k in ('label','key','click','timeout','weapon_id') if k in item}
            if 'key' in step and 'click' in step:raise ValueError('每步只允许一个输入')
            for tag in (('before','after') if 'key' in step or 'click' in step else ('after',)):
                step[tag]=crop_frame(item[tag],directory,f'{index}_{tag}.png')
            recipe['steps'][key]=step
        desk.save(directory/'recipe.json',recipe)
        steps[role]=recipe['steps']
    data={'weapons':ids,'profile':version,'trainer':spec.get('trainer')}
    for group in ('equipment','preparation','ready'):
        order=spec.get(group,[])
        if group=='equipment' or spec.get('trainer'):
            if {role for role,key in order}!={'host','peer'}:raise ValueError('缺少双端步骤 '+group)
        for role,key in order:
            if key not in steps[role]:raise ValueError('步骤未定义 '+key)
            desk.check_equipment_step(group,role,steps[role][key])
        if group in ('equipment','ready') and order:
            for role,weapon in zip(('host','peer'),ids):
                last=next(key for r,key in reversed(order) if r==role)
                proof=steps[role][last]
                if 'key' in proof or 'click' in proof or (group=='equipment' and proof.get('weapon_id')!=weapon):
                    raise ValueError('末步需要双端只读完成凭据')
        data[group]=order
    recovery=spec.get('menu_recovery',{})
    for role,mapping in recovery.items():
        for failed,corrective in mapping.items():
            if failed not in steps[role] or corrective not in steps[role]:raise ValueError('缺少已标注的菜单恢复步骤')
    data['menu_recovery']=recovery
    # Old profile remains intact until all frames decode and both recipes validate.
    desk.save(desk.LOCAL/'matchups'/('--'.join(ids)+'.json'),data)
    return version

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reviewed_annotations',type=Path)
    print(compile_recording(p.parse_args().reviewed_annotations))

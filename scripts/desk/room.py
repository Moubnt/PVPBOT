"""Replay the two measured menu paths. Observe each confirmation on its own node."""
import subprocess
import time
import uuid

from pvpbot2 import training_desk as desk


def peer_crab_empty(frame):
    """Recognize this peer's labelled, disabled pouch slot and its zero count."""
    import cv2
    import numpy as np
    from PIL import Image
    reference=desk.LOCAL/'peer_empty_boiled_crab.png'
    if not reference.is_file():
        return False
    with Image.open(reference) as ref, Image.open(frame) as shot:
        if shot.size!=(1600,900):
            return False
        actual=shot.crop((1324,245,1562,297)).convert('RGB')
        for rect in ((2,26,83,48),(214,33,236,49)):
            label=np.asarray(ref.crop(rect).convert('L'))
            field=np.asarray(actual.crop(rect).convert('L'))
            if field.std()<8 or cv2.matchTemplate(field,label,cv2.TM_CCOEFF_NORMED)[0,0]<.9:
                return False
        icon=(180,4,219,35)
        delta=np.asarray(actual.crop(icon),dtype=np.int16)-np.asarray(ref.crop(icon),dtype=np.int16)
        return bool(np.abs(delta).mean()<6)


def host_crab_empty(frame):
    import cv2
    import numpy as np
    from PIL import Image
    reference=desk.LOCAL/'host_empty_boiled_crab.png'
    if not reference.is_file():return False
    with Image.open(frame) as shot,Image.open(reference) as ref:
        if shot.size!=(1600,900):return False
        patch=shot.crop((1310,215,1560,275))
        for box in ((14,35,96,58),(235,44,250,59)):
            saved=np.asarray(ref.crop(box).convert('L'))
            got=np.asarray(patch.crop(box).convert('L'))
            if min(saved.std(),got.std())<7 or cv2.matchTemplate(got,saved,cv2.TM_CCOEFF_NORMED)[0,0]<.90:return False
        icon=(193,11,231,40)
        return bool(np.abs(np.asarray(ref.crop(icon),dtype=np.int16)-np.asarray(patch.crop(icon),dtype=np.int16)).mean()<9)


class Room:
    def __init__(self,co):
        self.co=co
        self.peer=desk.Peer()
        self.folder=desk.STATE/'preflight'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.frames={}
        self.refs={}

    def note(self,phase):
        self.co.note(dict(event='双机准备',phase=phase))
        progress=getattr(self.co,'preparation_progress',None)
        if progress:progress(phase)

    def worker(self,role,action,step=''):
        w=desk.Worker(self.peer,role,action,step=step)
        result=w.wait(30,self.co.guard)
        if action=='menu':
            if role=='peer':self.peer.pull(w.rel+'/game.jpg',w.folder/'game.jpg')
            self.frames[role]=w.folder/'game.jpg'
        return result

    def menu(self,role,*keys):
        return self.worker(role,'menu',' '.join(keys))

    def check_peer_reset_stock(self):
        """Look at the pouch without activating its item or changing equipment."""
        role='peer'
        pause=('b2e70b2',(42,344,99,400))
        self.menu(role)
        if not self.match(role,*pause):
            self.menu(role,'esc','wait0.4')
        if not self.match(role,*pause):
            return None
        self.menu(role,'m1525,269')
        frame=self.frames[role]
        return str(frame) if peer_crab_empty(frame) else None

    def check_host_reset_stock(self):
        pause=('3698cae',(42,339,99,392))
        self.menu('host')
        if not self.match('host',*pause):self.menu('host','esc','wait0.4')
        self.require('host',*pause,'房主菜单')
        self.menu('host','m1525,269')
        frame=self.frames['host']
        self.menu('host','esc','wait0.4')
        return str(frame) if host_crab_empty(frame) else None

    def match(self,role,ref,rect):
        import cv2
        import numpy as np
        from PIL import Image
        def crop(path,box):
            with Image.open(path) as image:
                return np.asarray(image.convert('L').crop(box))
        if (ref,rect) not in self.refs:
            files=[p for key in ('work','received') for p in (desk.STATE/key).glob(ref+'*/game.jpg')]
            if len(files)!=1:raise RuntimeError('缺少校准画面 '+ref)
            self.refs[ref,rect]=crop(files[0],rect)
        template=self.refs[ref,rect]
        # The peer can render the bag title 2 px higher while the grid stays
        # fixed. Search only the affected labels, never shift click targets.
        margin=3 if role=='peer' and ref in ('1814523','197c39a','7c74d30','6889a0c','2c8efa24b') else 0
        x,y,r,b=rect
        actual=crop(self.frames[role],(x-margin,y-margin,r+margin,b+margin))
        if template.std()<=4:return False
        scores=cv2.matchTemplate(actual,template,cv2.TM_CCOEFF_NORMED)
        if scores[margin,margin]>.77:return True
        if role=='peer' and ref in ('197c39a','7c74d30') and np.max(scores)<=.77:
            # For the alternate font rendering require the same item's name
            # and its large icon. No fallback between different items.
            alt={'197c39a':'26c3f52675','7c74d30':'c52382c2f5'}[ref]
            if next((desk.STATE/'received').glob(alt+'*/game.jpg'),None):
                return self.match(role,alt,rect) and self.match(role,alt,(1020,160,1148,293))
        if role=='peer' and ref=='6889a0c' and rect==(671,680,957,738) and np.max(scores)<=.77:
            # Calibrated alternate scaling. Check both the join text and
            # the confirm/close footer, not the banner behind the message.
            if next((desk.STATE/'received').glob('2c8efa24b*/game.jpg'),None):
                return (self.match(role,'2c8efa24b',(684,700,917,722))
                        and self.match(role,'2c8efa24b',(714,741,880,773)))
        if not margin or not np.max(scores)>.77:return False
        if ref=='1814523' and rect==(42,66,184,110):
            # Independent inventory tab strip, well away from item highlights.
            return self.match(role,ref,(106,172,560,207))
        return True

    def require(self,role,ref,rect,label,seconds=12):
        end=time.monotonic()+seconds
        while not self.match(role,ref,rect):
            self.co.guard()
            if time.monotonic()>end:
                raise RuntimeError(f'{role} 未看到「{label}」，画面编号 {self.frames[role].parent.name}')
            time.sleep(.45)
            self.menu(role)

    def peer_item_submenu(self):
        # The action menu follows the selected grid cell. Search its E/Q
        # footer inside the grid, excluding the permanent help bar at y=807.
        import cv2
        if not self.match('peer','1814523',(42,66,184,110)):
            return False
        frame=cv2.imread(str(self.frames['peer']),cv2.IMREAD_GRAYSCALE)
        for prefix in ('a389ac','0420eed1a0'):
            key=('peer_item_footer',prefix)
            if key not in self.refs:
                ref=next((desk.STATE/'received').glob(prefix+'*/game.jpg'),None)
                if ref is None:continue
                self.refs[key]=cv2.imread(str(ref),cv2.IMREAD_GRAYSCALE)[705:735,448:599]
            scores=cv2.matchTemplate(frame[300:798,80:900],self.refs[key],cv2.TM_CCOEFF_NORMED)
            if cv2.minMaxLoc(scores)[1]>.84:return True
        return False

    def boot(self,role,mode,task):
        from pvpbot.remote.client import RemoteError,RemoteProcessLeaseRenewer
        ref=next((desk.STATE/('work' if role=='host' else 'received')).glob(
            ('83fe677' if role=='host' else 'cf433f1')+'*/result.json'))
        game=desk.read(ref)['game']
        args=[mode,task,game]
        script='scripts/desk/boot.py'
        if role=='host':
            subprocess.run([desk.PYTHON,str(desk.ROOT/script),*args],cwd=desk.ROOT,
                           check=True,timeout=190,creationflags=subprocess.CREATE_NO_WINDOW)
            return desk.read(desk.STATE/'launch'/task/(mode+'.json'))
        proc=self.peer.rpc('start_process',dict(script=script,args=args,operation_id=uuid.uuid4().hex,control_lease_ttl_s=6))
        renew=RemoteProcessLeaseRenewer(self.peer.host,self.peer.config,proc)
        renew.start()
        try:
            until=time.monotonic()+185
            while time.monotonic()<until:
                self.co.guard();renew.raise_if_failed()
                try:result=self.peer.rpc('processes',dict(process_id=proc['process_id']))['processes'][0]
                except RemoteError as exc:
                    if not str(exc).startswith('cannot reach '):raise
                    continue
                if not result['running']:
                    if result['exit_code']!=0:
                        log=self.folder/('peer_boot_'+proc['process_id']+'.log')
                        self.peer.pull(result['log_path'],log)
                        raise RuntimeError('陪练启动器 '+mode+' 未完成，诊断 '+str(log))
                    path=self.folder/('peer_'+mode+'.json')
                    self.peer.pull('runs/training_desk/launch/'+task+'/'+mode+'.json',path)
                    value=desk.read(path)
                    if mode=='inspect':path.unlink()
                    return value
                time.sleep(.4)
            raise TimeoutError('陪练启动器超时')
        finally:renew.stop()

    def enter(self,role):
        end=time.monotonic()+150
        last=''
        sent=0
        no_game_since=None
        while time.monotonic()<end:
            self.co.guard()
            try:self.menu(role)
            except RuntimeError as error:
                if '0 个游戏进程、0 个游戏主窗口' in str(error):
                    if no_game_since is None:no_game_since=time.monotonic()
                    if time.monotonic()-no_game_since>=12:
                        raise RuntimeError(role+' 启动后游戏进程退出') from error
                time.sleep(1);continue
            no_game_since=None
            host=role=='host'
            screens=[('press','f25bf92' if host else 'eba3d7c',(715,674,885,728)),
                     ('unclean_exit','6968ce2' if host else 'cdef202',(566,324,1039,493)),
                     ('coop','db4a26a' if host else '645d1f1',(571,377,1035,466)),
                     ('mod','6f7e3bf' if host else '8f984d4',(571,377,1035,466)),
                     ('continue','20ded86' if host else '847cdfa',(718,640,878,748))]
            found=next((key for key,ref,rect in screens if self.match(role,ref,rect)),None)
            if found:
                if last!=found or time.monotonic()-sent>3:
                    self.menu(role,'e');last=found;sent=time.monotonic()
                time.sleep(1);continue
            try:own=self.worker(role,'effects')['own']
            except RuntimeError:own=None
            if own==('ExampleHost' if role=='host' else 'ExampleGuest'):return
            last=''
            time.sleep(1)
        raise TimeoutError(role+' 未进入本人角色')

    def inventory(self,role):
        host=role=='host'
        heading=('04a5733',(42,26,184,66)) if host else ('1814523',(42,66,184,110))
        pause=('3698cae',(42,339,99,392)) if host else ('b2e70b2',(42,344,99,400))
        until=time.monotonic()+25
        self.menu(role)
        while not self.match(role,*heading):
            self.co.guard()
            if time.monotonic()>=until:raise RuntimeError(role+' 未能打开置物包')
            if self.match(role,*pause):
                self.menu(role,'c136,368' if host else 'c136,374')
            else:
                self.menu(role,'esc','wait0.4')

    def item(self,role,xy):
        self.inventory(role)
        target={'318,505':('197c39a',(619,128,771,153)),
                '408,505':('7c74d30',(619,128,725,153))}.get(xy) if role=='peer' else None
        if target is None:
            self.menu(role,'c'+xy,'e','wait1')
            return
        for _ in range(2):
            if self.peer_item_submenu():
                self.menu(role,'q','wait0.3')
            self.menu(role,'m800,315','m'+xy)
            if self.match(role,*target) and not self.peer_item_submenu():
                self.menu(role,'e','wait0.3')
                if self.match(role,*target) and self.peer_item_submenu():
                    self.menu(role,'e','wait1')
                    return
            self.inventory(role)
        raise RuntimeError(role+' 未能确认目标道具的使用菜单 '+xy+' '+self.frames[role].parent.name)

    def effects(self,role):
        receipts=[]
        for effect,xy in [(46000000,'142,612' if role=='host' else '318,505'),
                          (46000200,'232,612' if role=='host' else '408,505')]:
            def on():
                rows=[x[str(effect)] for x in self.worker(role,'effects')['samples']]
                if not all(x['valid'] for x in rows) or len({x['present'] for x in rows})!=1:
                    raise RuntimeError(role+' 道具状态不稳定')
                return rows[0]['present']
            active=on()
            if active:
                self.item(role,xy)
                if on():raise RuntimeError(role+' 重新使用道具时未观察到关闭 '+str(effect))
            self.item(role,xy)
            if not on():raise RuntimeError(role+' 道具未启用 '+str(effect))
            receipts.append(dict(effect=effect,initial=active,used=True,enabled=True))
        desk.save(self.folder/(role+'_items.json'),receipts)

    def enable_pvp(self):
        self.note('房主使用判官法典，确认开启 PvP')
        book=('5b3fbcc',(617,90,728,126))
        use=('607f180',(387,472,468,512))
        mode=('995835e',(716,639,904,665))
        for attempt in range(2):
            self.inventory('host')
            self.menu('host','m800,315','m232,507','wait0.3')
            self.require('host',*book,'判官法典')
            if not self.match('host',*use):self.menu('host','e','wait0.35')
            self.require('host',*use,'判官法典的使用选项')
            self.require('host',*book,'当前使用的判官法典')
            self.menu('host','e','wait0.65')
            try:
                self.require('host',*mode,'切换 PvP 模式')
                break
            except InterruptedError:raise
            except RuntimeError:
                if attempt:raise
                self.co.guard()
        self.menu('host','e','wait0.5')
        if not self.match('host','29a6972',(728,637,874,659)):
            raise RuntimeError('未读到 PvP 已启用提示')

    def crab_detail(self,role):
        # A delayed first menu frame can still show the top-level equipment
        # selection. Leave the menu before a single new read, never use an item.
        try:
            return self._crab_detail_once(role)
        except RuntimeError as error:
            if not str(error).startswith(role+' 未核实螃蟹详情名称、持有数和上限 '):
                raise
            self.co.guard()
            return self._crab_detail_once(role,retry=True)

    def _crab_detail_once(self,role,*,retry=False):
        import cv2
        import numpy as np
        from PIL import Image
        host=role=='host'
        pause=('3698cae',(42,339,99,392)) if host else ('b2e70b2',(42,344,99,400))
        self.menu(role)
        for _ in range(3):
            if self.match(role,*pause):break
            self.co.guard()
            self.menu(role,'esc','wait0.5')
        self.require(role,*pause,'角色菜单')
        if retry:
            self.menu(role,'m1525,269','wait0.3')
            self.co.guard()
        self.menu(role,'m1525,269','f','wait0.6' if retry else 'wait0.4')
        frame=self.frames[role]
        try:
            top=90 if host else 123
            y=93 if host else 86
            with Image.open(frame) as im,Image.open(desk.LOCAL/(role+'_crab_detail_99.png')) as template:
                if im.size!=(1600,900):raise RuntimeError(role+' 角色菜单尺寸已改变')
                panel=im.convert('L').crop((615,top,895,top+140))
                refs=[template.convert('L')]
                sharp=desk.LOCAL/'peer_crab_detail_99_sharp.jpg'
                if role=='peer' and sharp.is_file():
                    # A second, manually verified 99/99 capture. Match a single
                    # rendering of every label, never mix text from two frames.
                    with Image.open(sharp) as extra:
                        if extra.size==im.size:
                            refs.append(extra.convert('L').crop((615,top,895,top+140)))
                def similarity(ref,box):
                    a,b=[np.array(i.crop(box)) for i in (panel,ref)]
                    return float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0])
                boxes=((3,3,111,36),(24,y,104,y+20),(230,y,269,y+20))
                def score(ref):
                    scores=[similarity(ref,box) for box in boxes]
                    return min(scores) if np.isfinite(scores).all() else -1.
                ref=max(refs,key=score)
                if score(ref)<.92:
                    raise RuntimeError(role+' 未核实螃蟹详情名称、持有数和上限 '+str(frame))
                box=(166,y,198,y+19)
                digits=np.array(panel.crop(box))
                if digits.max()-int(digits.min())<36 or digits[:,16:].std()<8:
                    raise RuntimeError(role+' 持有数缺少可辨认数字 '+str(frame))
                count=99 if similarity(ref,box)>.98 else None
                return str(frame),digits,count
        finally:
            self.menu(role,'esc','wait0.5')
            if self.match(role,*pause):self.menu(role,'esc','wait0.5')
            if self.match(role,*pause):raise RuntimeError(role+' 背包菜单尚未关闭')

    def verify_jar(self,role,actual,*,fresh=False,jar_on=True):
        import cv2
        identity={key:actual[key] for key in ('own','game_instance','table_sha256','extensions')}
        if not all(sample['46000200']=={'valid':True,'present':jar_on}
                   for sample in actual['samples']) or len(actual['samples'])!=3:
            raise RuntimeError(role+' 盈满之壶开关状态未确认')
        suffix='_jar' if jar_on else '_jar_off'
        receipt=desk.STATE/'supervisor/supply'/(role+suffix+'.json')
        prior=desk.read(receipt) if receipt.is_file() else {}
        method='inventory_held_count_v1'
        if not fresh and prior.get('verified') is True and prior.get('method')==method and prior.get('identity')==identity:
            return prior
        proof=dict(identity=identity,method=method,verified=False,jar_on=jar_on,pool_edition=actual['pool_edition'],
                   uses=[],folder=str(self.folder))
        desk.save(receipt,proof)
        before,a,n_before=self.crab_detail(role)
        for _ in range(2 if jar_on else 1):
            use=self.menu(role,'testcrab')
            after,b,n_after=self.crab_detail(role)
            scores=[float(cv2.matchTemplate(a[:,s],b[:,s],cv2.TM_CCOEFF_NORMED)[0,0])
                    for s in (slice(None),slice(16,None))]
            valid=(use['game_pid']==identity['game_instance']['pid'] and 50180 in use['reset_animation']
                   and n_before==n_after and min(scores)>.97)
            proof['uses'].append(dict(before=before,after=after,held_before=n_before,held_after=n_after,animation=use['reset_animation'],
                                      digit_similarities=scores,unchanged=bool(valid)))
            desk.save(self.folder/(role+suffix+'_test.json'),proof)
            if not valid:
                desk.save(receipt,proof)
                raise RuntimeError(role+' 螃蟹复位实测未通过：吃蟹后数量改变或画面无法确认 '+after)
            before,a,n_before=after,b,n_after
        if role=='peer' and n_after is not None:
            desk.save(desk.STATE/'supervisor/supply/peer_stock.json',
                      dict(estimate=n_after,count=n_after,screen=after,preparation=str(self.folder)))
        proof['verified']=True
        desk.save(self.folder/(role+suffix+'_test.json'),proof)
        desk.save(receipt,proof)
        return proof

    def refill_at_peer_grace(self):
        self.menu('peer','g','wait0.5','f')
        self.require('peer','6417d5e',(64,501,173,534),'海滨斗场赐福')
        self.menu('peer','e','wait0.4','e','wait1')
        self.enter('peer')
        pause=('b2e70b2',(42,344,99,400))
        for _ in range(5):
            self.menu('peer')
            if self.match('peer',*pause):break
            self.menu('peer','esc','wait0.5')
        self.require('peer',*pause,'传送后的陪练菜单')
        self.menu('peer','m1525,269')
        from .reset_supply import match_count
        count,_=match_count(self.frames['peer'],desk.read(desk.LOCAL/'peer_crab_counts.json'))
        desk.save(self.folder/'peer_restock.json',dict(count=count,screen=str(self.frames['peer'])))
        self.menu('peer','esc','wait0.4')
        if count!=99:raise RuntimeError('已坐赐福，未核实随身螃蟹补足到 99')

    def prepare(self,*,restock=False):
        try:return self._prepare(restock)
        except InterruptedError:raise
        except (TimeoutError,RuntimeError) as exc:
            if not any(s in str(exc) for s in ('game_environment_probe_invalid_pair','陪练进房超时','未进入本人角色',
                                               '未能打开置物包','未看到「角色菜单」','未能确认目标道具的使用菜单','道具未启用',
                                               '未看到「判官法典','未看到「当前使用的判官法典','未看到「切换 PvP 模式」',
                                               '未读到 PvP 已启用提示','未看到「向流浪者开放世界」')):raise
            self.co.guard()
            reporter=getattr(self.co,'preparation_fault',None)
            if reporter:reporter(dict(event='入房准备未完成，双机重开一次',reason=str(exc)[:250]))
            self.note('入房准备未完成，关闭两个游戏并重新启动')
            return self._prepare(restock)

    def _prepare(self,restock):
        from pvpbot.remote.client import push_file
        self.co.guard()
        desk.legacy().assert_no_local_controller()
        push_file(desk.ROOT,self.peer.host,self.peer.config,desk.ROOT/'scripts/desk/boot.py')
        task=uuid.uuid4().hex
        self.note('核对两个启动器及已有房间口令')
        if self.boot('host','inspect',task)['match']!=self.boot('peer','inspect',task)['match']:
            raise RuntimeError('两端已有房间口令不同')
        for role in ('host','peer'):
            for attempt in range(2):
                self.note(role+(' 启动 Play Mod' if attempt==0 else ' 未进入角色，重新启动一次'))
                try:
                    self.boot(role,'launch',task)
                    self.enter(role)
                    break
                except InterruptedError:raise
                except (TimeoutError,RuntimeError,subprocess.SubprocessError) as error:
                    self.co.guard()
                    if attempt:raise
                    reporter=getattr(self.co,'preparation_fault',None)
                    if reporter:
                        reporter(dict(event='启动异常，准备重试一次',role=role,reason=str(error)[:250]))
        if restock:self.refill_at_peer_grace()
        return self.arrange()

    def arrange(self):
        self.note('本机传送到梅瑟莫的暗室')
        self.menu('host','g','wait0.5','f')
        self.require('host','f296149',(65,714,204,740),'梅瑟莫的暗室赐福行')
        self.menu('host','e')
        self.require('host','17799ae',(680,389,926,443),'梅瑟莫的暗室传送确认')
        self.menu('host','e','wait1')
        self.enter('host')
        self.item('host','318,400')
        self.require('host','5e9ed74',(691,688,914,713),'向流浪者开放世界')
        self.menu('host','e','wait1')
        self.effects('host')
        self.enable_pvp()
        try:return self.join_host()
        except InterruptedError:raise
        except (TimeoutError,RuntimeError) as exc:
            if 'game_environment_probe_invalid_pair' not in str(exc) and '陪练进房超时' not in str(exc):raise
            self.note('陪练尚未入房，重新使用加入道具')
            return self.join_host()

    def join_host(self):
        self.note('陪练加入房主世界')
        self.menu('peer')
        if not self.match('peer','6889a0c',(671,680,957,738)):
            self.item('peer','142,401')
        self.require('peer','6889a0c',(671,680,957,738),'加入其他世界')
        self.menu('peer','e','wait1')
        end=time.monotonic()+70
        while True:
            self.co.guard()
            try:
                pair=desk.legacy().fresh_game_environment(self.folder/uuid.uuid4().hex,self.folder)
                if pair['healthy'] and pair['reciprocal_names']==['ExampleHost','ExampleGuest']:break
            except (RuntimeError,ValueError):
                if time.monotonic()>=end:raise
            if time.monotonic()>=end:raise TimeoutError('陪练进房超时')
            time.sleep(1)
        self.effects('peer')
        for role in ('host','peer'):
            actual=self.worker(role,'effects')
            if actual['pool_edition']['edition']=='pool_203_crab_v1':
                old=desk.STATE/'supervisor/supply'/(role+'_jar_off.json')
                evidence=desk.read(old) if old.is_file() else {}
                if (not evidence.get('verified') or evidence.get('method')!='inventory_held_count_v1'
                        or evidence['identity']['table_sha256']!=actual['table_sha256']):
                    xy='232,612' if role=='host' else '408,505'
                    self.item(role,xy)
                    try:self.verify_jar(role,self.worker(role,'effects'),fresh=True,jar_on=False)
                    finally:self.item(role,xy)
                    actual=self.worker(role,'effects')
            self.verify_jar(role,actual,fresh=True)
        self.co.guard()
        pair=desk.legacy().fresh_game_environment(self.folder/uuid.uuid4().hex,self.folder)
        if not pair.get('healthy') or pair.get('reciprocal_names')!=['ExampleHost','ExampleGuest']:
            raise RuntimeError('game_environment_probe_invalid_pair')
        desk.save(self.folder/'prepared.json',dict(map='梅瑟莫的暗室',pair=pair,
                  evidence={k:str(v) for k,v in self.frames.items()}))
        return self.folder

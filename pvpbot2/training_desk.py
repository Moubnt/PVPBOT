"""Desktop training coordinator. Importing this module has no side effects."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from . import desk_assistant

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'runs/training_desk'
LOCAL=ROOT/'configs/local/training_desk'
KEY=LOCAL/'deepseek.dpapi'
MIRROR='flame_thrust'
SCRIPT='scripts/desk_worker.py'
PYTHON=str(Path(sys.executable).with_name('python.exe'))

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        deadline=time.monotonic()+2
        while True:
            try:
                os.replace(temp,path)
                break
            except PermissionError as error:
                if getattr(error,'winerror',None) not in (5,32,33) or time.monotonic()>=deadline:
                    raise
                time.sleep(.025)
    finally:
        temp.unlink(missing_ok=True)

def weapons():
    p=LOCAL/'weapons.json'
    return read(p) if p.exists() else {MIRROR:{'name':'火焰枪小刺'}}

def selected_weapons():
    path=LOCAL/'selection.json'
    old=read(path) if path.exists() else []
    peer=old[1] if isinstance(old,list) and len(old)==2 and old[1] in weapons() else MIRROR
    pair=[MIRROR,peer]
    if old!=pair:save(path,pair)
    return pair

def check_own_weapon(host):
    if host!=MIRROR:raise ValueError('我方武器固定为火焰枪小刺')

def check_equipment_step(group,role,step):
    if group=='equipment' and role=='host' and ('key' in step or 'click' in step):
        raise ValueError('我方装备步骤只能核验火焰枪小刺')

def new_weapon(name):
    name=name.strip()
    if not name or len(name)>60 or any(ord(c)<32 for c in name):raise ValueError('请输入 1 至 60 字的名称')
    data=weapons()
    if name.casefold() in {v['name'].casefold() for v in data.values()}:raise ValueError('名称已经存在')
    key=uuid.uuid4().hex
    data[key]={'name':name}
    save(LOCAL/'weapons.json',data)
    return key

def legacy():
    folder=ROOT/'runs/analysis/full_tactics_001/spacing163'
    for path in [folder,ROOT/'scripts']:
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    import run_long265
    return run_long265

def checks():
    ledger=read(ROOT/'runs/training_tracks/duel328/progress.json')
    adopted=read(ROOT/'runs/verified/core_full_tactics_v836.json')
    models={}
    for role,folder in [('主线',Path(ledger['main_checkpoint'])),('克隆',Path(ledger['clone_checkpoint'])),
                        ('采用',ROOT/adopted['checkpoint'])]:
        meta=read(folder/'manifest.json')
        for name,digest in meta['files'].items():
            with (folder/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(role+'检查点文件损坏')
        models[role]=meta['manifest']['policy_version']
    return {'模型':models,'已结算周期':ledger['cycle'],'训练账本':ledger['status'],
            'D盘可用GiB':round(shutil.disk_usage(ROOT).free/2**30,1),'助手密钥已设置':KEY.exists()}

def transport_probe():
    from pvpbot.remote.client import discover_nodes
    config=read(ROOT/'configs/local/dual_machine_peer.json')
    host,port=config['host'],config['rpc_port']
    report={'time':time.time(),'host':host,'port':port,'tcp_connected':False}
    try:
        nodes=discover_nodes(timeout_s=2)
        report['udp_matches_saved_identity']=any(n.get('node_id')==config['node_id'] and
            n.get('host')==host and n.get('rpc_port')==port for n in nodes)
    except OSError as error:
        report['discovery_error']=str(error)
    connection=http.client.HTTPConnection(host,port,timeout=3)
    try:
        connection.connect()
        report['tcp_connected']=True
        connection.request('GET','/health')
        report['health_status']=connection.getresponse().status
    except OSError as error:
        report['health_error']=str(error)
    finally:connection.close()
    return report

class Peer:
    def __init__(self):
        from pvpbot.remote.client import require_remote_control_capabilities,push_file
        from pvpbot.remote.protocol import load_link_config
        conf=read(ROOT/'configs/local/dual_machine_peer.json')
        self.host=conf['host']
        self.config=load_link_config(ROOT)
        legacy().authenticated_peer()
        require_remote_control_capabilities(self.host,self.config)
        result=push_file(ROOT,self.host,self.config,ROOT/SCRIPT)
        if result['sha256']!=hashlib.sha256((ROOT/SCRIPT).read_bytes()).hexdigest():raise RuntimeError('陪练组件校验失败')
    def rpc(self,action,args):
        from pvpbot.remote.client import rpc
        return rpc(self.host,self.config,action,args,timeout_s=5)
    def pull(self,remote,target):
        from pvpbot.remote.client import pull_file
        return pull_file(ROOT,self.host,self.config,remote,target)
    def flag(self,folder,name):
        self.rpc('write_file',dict(path=folder+'/'+name,content_b64='',sha256=hashlib.sha256(b'').hexdigest()))
    def install_recipe(self,profile):
        from pvpbot.remote.client import push_file
        folder=LOCAL/'recipes'/profile/'peer'
        config=read(folder/'recipe.json')
        files={folder/'recipe.json'}
        for step in config['steps'].values():
            for label in ('before','after'):
                if label not in step:continue
                ref=(folder/step[label]['template']).resolve(strict=True)
                if not ref.is_relative_to(folder) or ref.suffix.lower()!='.png':raise ValueError('陪练模板无效')
                files.add(ref)
        for path in sorted(files,key=lambda p:p.suffix=='.json'):
            result=push_file(ROOT,self.host,self.config,path)
            if result['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('陪练准备文件校验失败')

class Worker:
    def __init__(self,peer,role,action,*,step='',seconds=900,profile=''):
        from pvpbot.remote.client import RemoteProcessLeaseRenewer
        self.peer,self.role,self.action=peer,role,action
        self.task=uuid.uuid4().hex
        self.rel='runs/training_desk/work/'+self.task
        self.folder=(STATE/'received'/self.task) if role=='peer' else ROOT/self.rel
        self.folder.mkdir(parents=True,exist_ok=True)
        args=[action,self.task,'--role',role,'--seconds',str(seconds),'--step',step,'--profile',profile]
        self.renewer=None
        if role=='host':
            self.proc=subprocess.Popen([PYTHON,str(ROOT/SCRIPT),*args,'--parent',str(os.getpid())],cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            row=peer.rpc('start_process',dict(script=SCRIPT,args=args,operation_id=self.task,control_lease_ttl_s=6))
            self.pid=row['process_id']
            self.renewer=RemoteProcessLeaseRenewer(peer.host,peer.config,row)
            self.renewer.start()
    def flag(self,name):
        if self.role=='host':(self.folder/name).touch()
        else:self.peer.flag(self.rel,name)
    def wait(self,timeout,guard):
        until=time.monotonic()+timeout
        try:
            while time.monotonic()<until:
                guard()
                if self.role=='host':
                    if self.proc.poll() is not None:break
                else:
                    self.renewer.raise_if_failed()
                    rows=self.peer.rpc('processes',{'process_id':self.pid})['processes']
                    if len(rows)!=1:raise RuntimeError('陪练任务身份丢失')
                    if not rows[0]['running']:break
                time.sleep(.25)
            else:raise TimeoutError(self.role+' 操作超时')
            if self.role=='peer':self.peer.pull(self.rel+'/result.json',self.folder/'result.json')
            result=read(self.folder/'result.json')
            if result.get('role')!=self.role or result.get('action')!=self.action:raise RuntimeError('回执不匹配')
            if result.get('stopped'):raise InterruptedError(result['error'])
            if not result['ok']:
                error=RuntimeError(result['error'])
                error.observation={k:v for k,v in result.get('observation',{}).items()
                                   if k in ('game_foreground','input_sent','target_seen') and type(v)==bool}
                raise error
            return result
        except BaseException:
            self.flag('cancel')
            raise
        finally:
            if self.renewer:self.renewer.stop()
    def get_video(self):
        if self.role=='peer':
            for name in ('clips.json','recording.json','frames.jsonl'):
                self.peer.pull(self.rel+'/'+name,self.folder/name)
        clips=read(self.folder/'clips.json')
        if not clips:raise RuntimeError('录制未产生视频')
        for row in clips:
            filename=row['file']
            if not re.fullmatch(r'clip_\d{4}\.mp4',filename):raise ValueError('无效的录像索引')
            if self.role=='peer':self.peer.pull(self.rel+'/'+filename,self.folder/filename)
        return str(self.folder)

def match_plan(host,peer,training):
    check_own_weapon(host)
    config=LOCAL/'matchups'/f'{host}--{peer}.json'
    if not config.exists():raise ValueError('已保存武器选择。等待两端进游戏和换装录像，校准后开放同步。')
    data=read(config)
    if data.get('weapons')!=[host,peer]:raise ValueError('配置中的两端武器与选择不符')
    if training and (data.get('trainer')!='duel328' or (host,peer)!=(MIRROR,MIRROR)):
        raise ValueError('该武器组合尚未绑定经验证的训练陪练')
    if not re.fullmatch('[a-f0-9]{32}',data.get('profile','')):raise ValueError('准备脚本版本无效')
    configs={}
    for role in ('host','peer'):
        cfg=read(LOCAL/'recipes'/data['profile']/role/'recipe.json')
        if cfg.get('calibrated') is not True:raise ValueError(role+'录像待校准')
        configs[role]=cfg
    sets=['equipment'] if not training else ['preparation','equipment','ready']
    for group in sets:
        steps=data[group]
        if not steps or {r for r,s in steps}!={'host','peer'}:raise ValueError(group+'缺少双端步骤')
        for role,key in steps:
            step=configs[role]['steps'][key]
            check_equipment_step(group,role,step)
            if 'after' not in step:raise ValueError('步骤缺少完成凭据')
            if ('key' in step or 'click' in step) and 'before' not in step:raise ValueError('输入缺少界面识别凭据')
        if group in ('equipment','ready'):
            for role in configs:
                final=next(s for r,s in reversed(steps) if r==role)
                proof=configs[role]['steps'][final]
                if 'key' in proof or 'click' in proof:raise ValueError('最终核验必须只读')
                if group=='equipment' and proof.get('weapon_id')!={'host':host,'peer':peer}[role]:
                    raise ValueError('缺少实际武器识别凭据')
    return data

class Coordinator:
    def __init__(self,notify):
        self.notify=notify
        self.finish=threading.Event()
        self.cancel=threading.Event()
    def guard(self):
        if self.cancel.is_set():raise InterruptedError('用户已停止')
        reason=legacy().stop_reason(ROOT)
        if reason=='F10':
            from .desk_session import stop_snapshot
            observed=stop_snapshot(ROOT/'runs/STOP')
            if observed and observed[-1]==b'':
                save(STATE/'last_f10.json',{'inode':observed[0],'mtime_ns':observed[1]})
            raise InterruptedError('用户按下 F10，双端停止')
        if reason=='runs/PAUSE':
            detail=(ROOT/'runs/PAUSE').read_text(encoding='utf8',errors='replace')[:180]
            if detail.startswith('DS:'):raise InterruptedError('DeepSeek 监查暂停 · '+detail[3:].strip())
            raise InterruptedError('项目已暂停 · '+(detail or reason))
        if reason:raise InterruptedError('训练已停止 · '+reason)
    def note(self,event):
        save(STATE/'events'/f'{time.time_ns()}_{uuid.uuid4().hex[:6]}.json',event)
        self.notify(event)
    def ask(self,event,choices,default):
        if getattr(self,'ds_recovery_enabled',True) is False:
            self.note(dict(event='本地处置',action=default))
            return default
        try:result=desk_assistant.advise(KEY,event,choices)
        except Exception as e:
            result={'action':default,'summary':'助手未完成请求（'+desk_assistant.failure_reason(e)+'），采用本地处置。'}
        self.note(dict(event='助手',**result))
        return result['action']
    def probe(self):
        stage='认证陪练节点、核对版本并同步桌面组件'
        receipt={'time':time.time(),'ok':False}
        try:
            self.notify(stage)
            try:peer=Peer()
            except Exception as error:
                if 'timed out' not in str(error).lower():raise
                transport=transport_probe()
                receipt['transport']=transport
                if transport.get('health_status')==200:
                    peer=Peer()
                elif transport.get('udp_matches_saved_identity') and transport['tcp_connected']:
                    raise RuntimeError('找到原陪练节点，TCP 已连接，但健康查询未取得有效应答。请在节点窗口按 Esc 后重试，仍超时再重启原节点。') from error
                else:
                    raise RuntimeError('已保存的陪练地址未通过健康查询，请核对陪练节点窗口与局域网连接。') from error
            for role in ('host','peer'):
                stage={'host':'本机桌面核验','peer':'陪练桌面核验'}[role]
                self.notify(stage)
                receipt[role]=Worker(peer,role,'probe').wait(25,self.guard)
            receipt['ok']=True
            return receipt
        except Exception as error:
            receipt.update(stage=stage,error=str(error))
            raise RuntimeError(f'{stage}失败 · {error}') from error
        finally:
            save(STATE/'connection.json',receipt)
    def record(self,selected=None):
        if selected:check_own_weapon(selected[0])
        self.guard()
        peer=Peer()
        for role in ('host','peer'):Worker(peer,role,'probe').wait(25,self.guard)
        workers=[]
        try:
            for role in ('host','peer'):workers.append(Worker(peer,role,'record'))
            deadline=time.monotonic()+30
            for w in workers:
                while True:
                    self.guard()
                    if w.role=='peer':
                        w.renewer.raise_if_failed()
                        exists=peer.rpc('list',{'path':w.rel}).get('entries',[])
                        ready=any(row.get('path')==w.rel+'/recording.json' and row['size']>0 for row in exists)
                    else:
                        ready=(w.folder/'recording.json').is_file()
                    if ready:break
                    if time.monotonic()>deadline:raise TimeoutError(w.role+'录制首帧未确认')
                    time.sleep(.3)
            self.note({'event':'双端首帧已确认，正在录制','提示':'现在开始进游戏、设置房规和换装，再点结束录制。'})
            def track(w):
                sent=False
                def monitor():
                    nonlocal sent
                    self.guard()
                    if self.finish.is_set() and not sent:w.flag('finish');sent=True
                try:return w.wait(940,monitor)
                except BaseException:self.finish.set();raise
            videos,errors={},{}
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures={w:pool.submit(track,w) for w in workers}
                for w,future in futures.items():
                    try:future.result()
                    except Exception as error:errors[w.role]=str(error)
            for w in workers:
                try:videos[w.role]=w.get_video()
                except Exception as error:errors[w.role+'_archive']=str(error)
            manifest=STATE/'recordings'/f'{time.time_ns()}.json'
            save(manifest,{'videos':videos,'selected':selected,'complete':not errors,'errors':errors,
                 'tasks':{w.role:w.task for w in workers},
                 'weapon_names':[weapons()[v]['name'] for v in selected] if selected else []})
            if errors:raise RuntimeError('录制中断，已归档可取回的片段。'+str(manifest)+' '+str(errors))
            return {'录像已归档':videos}
        finally:
            for w in workers:
                if w.renewer:w.renewer.stop()
                if not (w.folder/'result.json').exists():
                    try:w.flag('cancel')
                    except OSError:pass
    def train_cycle(self):
        from .desk_metrics import ExamWatch
        ledger=ROOT/'runs/training_tracks/duel328/progress.json'
        before=read(ledger)
        if before['status'] not in ('prepared','completed_cycle','completed_time_limit'):
            raise RuntimeError('上一训练段待核对已入账更新')
        self.guard()
        watch=ExamWatch(ROOT,STATE)
        exams=[]
        def report(event):
            self.note(event)
            exams.append(event['current'])
            if event['event']=='冻结考卷下降':
                self.ask({k:v for k,v in event.items() if k!='source'},['report'],'report')
        def observe():
            try:
                progress=read(ledger)
                if progress['cycle']>before['cycle']:watch.scan(progress,report)
            except (OSError,ValueError,KeyError) as exc:
                self.notify({'event':'考卷读取待重试','原因':type(exc).__name__})
        log=STATE/'trainer.log'
        with log.open('ab') as stream:
            p=subprocess.Popen([PYTHON,str(ROOT/'scripts/run_duel_selfplay.py'),'--launch'],
                               cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            while p.poll() is None:
                if self.cancel.is_set():(ROOT/'runs/STOP').touch(exist_ok=True)
                observe()
                time.sleep(2)
        observe()
        self.guard()
        after=read(ledger)
        if p.returncode or after['status'] not in ('completed_time_limit','completed_cycle') or after['cycle']!=before['cycle']+1:
            raise RuntimeError('训练异常终止，须核对本轮已提交的更新')
        return {'event':'轮次完成','cycle':after['cycle'],'主线累计更新':after['main_PPO_updates'],
                '克隆累计更新':after['clone_PPO_updates'],'本轮已读冻结考卷':exams}
    def operate(self,host,peer_id,training):
        data=match_plan(host,peer_id,training)
        retry=False
        self.guard()
        if training:
            if read(ROOT/'runs/当前状态.json').get('automatic_training_hold'):raise RuntimeError('原训练器处于保留状态')
            if read(ROOT/'runs/training_tracks/duel328/progress.json')['status'] not in ('prepared','completed_cycle','completed_time_limit'):
                raise RuntimeError('旧训练账本尚待核对')
            checks()
        try:
            peer=Peer()
            peer.install_recipe(data['profile'])
        except Exception as error:
            self.guard()
            result=self.ask({'event':'准备阶段未能连接或同步陪练','错误类型':type(error).__name__},
                            ['retry_step','stop'],'stop')
            if result=='stop':raise
            self.guard()
            peer=Peer()
            peer.install_recipe(data['profile'])
        def step(role,name,action='step'):
            self.guard()
            self.note({'event':'准备','端':role,'步骤':name})
            return Worker(peer,role,action,step=name,profile=data['profile']).wait(155,self.guard)
        save(STATE/'equipment.json',{'verified':False,'requested':[host,peer_id]})
        while True:
            phase='开始'
            try:
                self.guard()
                legacy().assert_no_local_controller()
                legacy().authenticated_peer()
                if training:
                    phase='启动游戏'
                    for role in ('host','peer'):step(role,'清理目标进程并启动','restart')
                for group in (['preparation','equipment','ready'] if training else ['equipment']):
                    for role,name in data[group]:
                        phase=group+'/'+role+'/'+name
                        try:step(role,name)
                        except InterruptedError:raise
                        except Exception as error:
                            self.guard()
                            if group=='equipment' and role=='host':
                                raise InterruptedError('我方火焰枪小刺核验未通过，请检查实际装备与识别画面') from error
                            options=['retry_step','stop']
                            if training and not retry:options.insert(1,'restart_pair_once')
                            fallback=options[1]
                            observation=getattr(error,'observation',{})
                            if observation.get('game_foreground') is False:options.append('focus_game')
                            recovery=data.get('menu_recovery',{}).get(role,{}).get(name)
                            if recovery:options.append('recover_menu')
                            decision=self.ask({'event':'菜单步骤未完成','阶段':phase,'观察':observation},options,fallback)
                            if decision=='stop':raise InterruptedError('助手停止本次准备')
                            if decision=='restart_pair_once':raise RestartRequested(phase)
                            if decision=='focus_game':step(role,'恢复目标游戏焦点','focus')
                            if decision=='recover_menu':step(role,recovery)
                            step(role,name)
                if training:
                    phase='同房核验'
                    fresh=legacy().fresh_game_environment(STATE/'preflight'/uuid.uuid4().hex,STATE)
                    if fresh.get('healthy') is not True:raise RuntimeError('双方角色未互相确认')
                save(STATE/'equipment.json',{'verified':True,'weapons':[host,peer_id],'verified_at':time.time()})
                if not training:return {'event':'双端换装已核验'}
                phase='训练'
                admitted=read(ROOT/'runs/training_tracks/duel328/progress.json')['cycle']+1
                result=self.train_cycle()
                phase='已结算'
                self.note(result)
                self.ask(result,['report'],'report')
                return result
            except InterruptedError:raise
            except Exception as error:
                self.guard()
                if phase=='已结算':raise
                offered=['restart_pair_once','stop'] if training and not retry else ['stop']
                action='restart_pair_once' if isinstance(error,RestartRequested) else self.ask(
                    {'event':'运行异常','阶段':phase,'错误类型':type(error).__name__},offered,offered[0])
                if action!='restart_pair_once':raise
                retry=True
                self.note({'event':'本次任务唯一的双机重启','原因':str(error)})
                if phase=='训练':
                    ledger=read(ROOT/'runs/training_tracks/duel328/progress.json')
                    if ledger['cycle']==admitted and ledger['status']=='needs_review':
                        subprocess.run([PYTHON,str(ROOT/'scripts/desk_reconcile.py'),str(admitted)],
                                       cwd=ROOT,check=True,timeout=120,creationflags=subprocess.CREATE_NO_WINDOW)
                    elif ledger['cycle']>=admitted or ledger['status'] not in ('prepared','completed_cycle','completed_time_limit'):
                        raise RuntimeError('账本与本次中断不一致，已保留恢复点') from error

class RestartRequested(RuntimeError):
    pass

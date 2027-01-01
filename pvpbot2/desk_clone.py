"""Human demonstrations recorded on the partner node, separate from self-play."""
from pathlib import Path
import subprocess
import time
import uuid

from . import training_desk as desk
from .input_runtime import WindowsControlMutex


def run_script(co, script, args, log, *, offline=False):
    with log.open('ab') as stream:
        process=subprocess.Popen([desk.PYTHON,'-u','-X','utf8',str(desk.ROOT/'scripts'/script),*map(str,args)],
                                 cwd=desk.ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        while process.poll() is None:
            if co.cancel.is_set():
                if offline:
                    process.terminate()
                else:
                    (desk.ROOT/'runs/STOP').touch(exist_ok=True)
                process.wait()
                raise InterruptedError('示范任务已停止')
            time.sleep(.4)
    if process.returncode:
        raise RuntimeError(f'{script} 未完成，请查看 {log}')


def record(co):
    name='desk_human_'+uuid.uuid4().hex[:12]
    run=desk.ROOT/'runs/live'/name
    log=desk.STATE/'recordings'/(name+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    co.guard()
    run_script(co,'record_partner_human.py',['--desk-demonstration','--name',name,'--episodes','6'],log)
    co.guard()
    run_script(co,'collect_human_capture.py',[run],log)
    demonstration(run)
    return f'六场示范已保存至 {run}'


def demonstration(run):
    run=Path(run).resolve(strict=True)
    config=desk.read(run/'configuration.json')['arguments']
    proof=desk.read(run/'human_partner/collection.json')
    summary=desk.read(run/'run_summary.json')
    exam=desk.read(run/'evaluations/frozen.json')
    panel=next((p for p in exam['results'] if p['policy_kind']=='model'),{})
    games=panel.get('rows',[])
    if (config.get('mode')!='evaluate' or config.get('opponent_styles')!=['human335_v1']
            or not proof.get('raw_data_verified') or proof.get('run_id')!=summary['run_id']
            or len(games)!=6 or len({g['episode_id'] for g in games})!=6
            or any(g['actual_metrics'].get('opponent_style')!='human335_v1' for g in games)):
        raise ValueError('请选择陪练真人完整六场的对局目录')
    source=Path(config['resume']).resolve(strict=True)
    if desk.read(source/'manifest.json')['manifest']['policy_version']!=exam['policy_version']:
        raise ValueError('示范模型版本与采集配置不一致')
    return source


def split_evidence(meta):
    return {(desk.ROOT/Path(name)).resolve():digest for name,digest in meta.get('source_evidence',{}).items()}


def fit(co, run):
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    try:
        run=Path(run).resolve(strict=True)
        source=demonstration(run)
        folder=desk.STATE/'opponents'/desk.MIRROR/'human_clones'/uuid.uuid4().hex
        folder.mkdir(parents=True)
        log=folder/'fit.log'
        dataset=run/'clone_dataset'
        if not (dataset/'audit.json').is_file():
            dataset=folder/'dataset'
            run_script(co,'build_human_clone_dataset.py',
                       ['--source',source,'--folder',run/'human_partner','--output',dataset],log,offline=True)
        from hashlib import file_digest
        evidence={}
        for path in (source/'manifest.json',run/'human_partner/human_inputs.jsonl',run/'human_partner/samples.jsonl'):
            with path.open('rb') as stream:
                evidence[path]=file_digest(stream,'sha256').hexdigest()
        digest=evidence[source/'manifest.json']
        for split in ('train','validation'):
            meta=desk.read(dataset/split/'manifest.json')
            recorded=split_evidence(meta)
            if (any(recorded.get(path)!=expected for path,expected in evidence.items())
                    or not meta.get('split_by_whole_game')):
                raise ValueError('示范数据与录制源模型不匹配')
        target=folder/'checkpoint'
        run_script(co,'train_human_clone.py',['--source',source,'--dataset',dataset,'--output',target],log,offline=True)
        report=desk.read(target/'BC_report.json')
        if (report.get('new_PPO')!=0 or report.get('learning_role')!='human_clone'
                or report['source_manifest_sha256']!=digest):
            raise ValueError('人工克隆回执异常')
        receipt=dict(weapon=desk.MIRROR,run=str(run),checkpoint=str(target),report=str(target/'BC_report.json'),
                     validation_improved=report['final']['validation']['event_weighted_NLL'] <
                                         report['initial']['validation']['event_weighted_NLL'])
        desk.save(folder/'result.json',receipt)
        if receipt['validation_improved']:
            desk.save(folder.parent/'latest.json',receipt)
            return f'人工克隆已保存，留出局的动作预测有改善。{target}'
        return f'已保存拟合记录，留出局的动作预测未改善。{target}'
    finally:
        lock.close()

"""DeepSeek adviser. Only aggregate game telemetry and enumerated choices cross the API."""
import json
import os
from pathlib import Path
import socket
import time
import urllib.error
import urllib.request

ENDPOINT='https://api.deepseek.com/chat/completions'
MODEL='deepseek-flash'
ROUND_FOCUS = {
    'review_spacing': '复核贴近后能否重新拉开距离',
    'review_attack_recovery': '复核对手打空后有没有实际反击命中',
    'watch_next_exam': '继续积累同条件冻结对局',
}
ALLOWED={'report','retry_step','focus_game','recover_menu','restart_pair_once','stop','nominate_tactic','continue_training', *ROUND_FOCUS}


def round_report(key_path, event):
    """The local scorecard owns the numbers. The analyst chooses the next review."""
    request = dict(event, 可选复核重点=ROUND_FOCUS, 要求='选择下一次复核重点。summary 简述选择即可。')
    focus = advise(key_path, request, list(ROUND_FOCUS))['action']
    labels = {'win':'胜', 'loss':'负', 'simultaneous_death':'同归于尽', 'timeout':'超时', 'draw':'平局'}
    score = '、'.join(f'{n}{labels.get(k,k)}' for k,n in event['outcomes'].items())
    number = event.get('mirror_round') or event['round']
    summary = f"第{number}轮 v{event['model']} 冻结对局，{score}。下次{ROUND_FOCUS[focus]}。"
    return dict(action='report', focus=focus, summary=summary)

def failure_reason(exc):
    """Only public exception classes and error codes, never URLs, headers or bodies."""
    if isinstance(exc,urllib.error.HTTPError):
        return f'HTTP {exc.code}'
    cause=exc.reason if isinstance(exc,urllib.error.URLError) else exc
    if not isinstance(cause,BaseException):
        return type(exc).__name__
    code=getattr(cause,'winerror',None) or getattr(cause,'errno',None)
    return type(cause).__name__+(f' ({code})' if isinstance(code,int) else '')

def _failed_before_submission(exc):
    if not isinstance(exc,urllib.error.URLError) or isinstance(exc,urllib.error.HTTPError):return False
    cause=exc.reason
    return isinstance(cause,ConnectionRefusedError) or (isinstance(cause,socket.gaierror)
           and cause.errno in (socket.EAI_AGAIN,11002))

def save_key(path:Path, key:str):
    import win32crypt
    key=key.strip()
    if not key or len(key)>512 or any(ord(c)<33 or ord(c)>126 for c in key):
        raise ValueError('请输入有效 API Key')
    path.parent.mkdir(parents=True,exist_ok=True)
    blob=win32crypt.CryptProtectData(key.encode(),'PVPBOT DeepSeek',None,None,None,1)
    temp=path.with_suffix('.writing')
    temp.write_bytes(blob)
    os.replace(temp,path)

def advise(key_path,event,choices,*,opener=None):
    import win32crypt
    if not choices or not set(choices)<=ALLOWED:raise ValueError('无效助手选项')
    key=win32crypt.CryptUnprotectData(key_path.read_bytes(),None,None,None,1)[1].decode()
    system=('你是双机游戏训练值班助手。只分析所给游戏事实，不推测未测结果。'
            '用中文输出 JSON 对象，包含 summary 字符串和 action 字符串。'
            'action 必须取自 offered。恢复时只选择已登记的单步或一次双端重开，用户停止优先。')
    data=dict(model=MODEL,messages=[dict(role='system',content=system),
              dict(role='user',content=json.dumps(dict(event=event,offered=choices),ensure_ascii=False))],
              response_format={'type':'json_object'},stream=False,max_tokens=700,thinking={'type':'disabled'})
    request=urllib.request.Request(ENDPOINT,json.dumps(data).encode(),headers={'Authorization':'Bearer '+key,
                                    'Content-Type':'application/json'})
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args):return None
    transport=opener or urllib.request.build_opener(NoRedirect()).open
    deadline=time.monotonic()+20
    try:
        response=transport(request,timeout=20)
    except urllib.error.URLError as exc:
        # DNS retry/refused connect precedes delivery. A lost response could
        # already have been billed, so the client does not resubmit that POST.
        if not _failed_before_submission(exc) or deadline-time.monotonic()<1:raise
        time.sleep(.35)
        response=transport(request,timeout=max(.1,deadline-time.monotonic()))
    with response:
        raw=json.loads(response.read(64000))
    result=json.loads(raw['choices'][0]['message']['content'])
    if result.get('action') not in choices or not isinstance(result.get('summary'),str):
        raise ValueError('助手回复格式或动作无效')
    return {'action':result['action'],'summary':result['summary'][:1800]}

"""DeepSeek's local inbox for the coordinator. Only compact duel statistics leave the PC."""
from pathlib import Path
from time import time_ns

from . import training_desk as desk

HOME=desk.STATE/'supervisor'


def round_focus_evidence(result):
    if not result.get('selfplay'):
        return {}
    from scripts.desk.tactical_review import HOME as tactics_home
    path = tactics_home/'selfplay'/f"v{result['version']}"/'review.json'
    try:
        review = desk.read(path)
        games = review['games']
        if review['exam'] != result['exam'] or len(games) != result['games']:
            return {}
        near = [game['close_exchanges'] for game in games]
        evidence=dict(可靠位置步=sum(g['position_samples'] for g in near),
                    近身步=sum(g.get('under_2p5_m',0) for g in near),
                    实际后滚拉开场数=sum(bool(g['backroll_spacing']) for g in games),
                    普通第一刀净抓空招场数=sum(bool(g['first_light_whiff_hits']) for g in games))
        if games and all('own_running_heavies' not in g for g in games):
            from scripts.desk.spacing_evidence import supplement
            try:
                extra=supplement(review)
                if extra:
                    desk.save(path.with_name('spacing_evidence.json'),dict(exam=review['exam'],episodes=extra))
                    games=[dict(g,**extra[g['episode']]) for g in games]
            except (OSError,ValueError,KeyError,TypeError,IndexError):
                evidence['跑重与后跑补充核对']='未完成'
        if games and all('backrun_first_hits' in g and 'own_running_heavies' in g for g in games):
            heavy=[r for g in games for r in g['own_running_heavies']]
            hits=[r for g in games for r in g['backrun_first_hits']]
            evidence['我方跑重']=dict(动画确认=len(heavy),确认打空=sum(r['status']=='whiff' for r in heavy),
                打空后同一后摇内承伤次数=sum(r['recovery_damage_observed']>0 for r in heavy),
                未确定=sum(r['status']=='unknown' for r in heavy))
            evidence['后跑拉开再普通轻一净抓同招后摇']=dict(
                场数=sum(bool(g['backrun_first_hits']) for g in games),提前选刀=sum(not h['pressed_after_miss'] for h in hits),
                确认打空才选刀=sum(h['pressed_after_miss'] for h in hits))
        if games and all(g.get('flame_spear_roll',{}).get('observed_steps') for g in games):
            labels={'spawns':'观察到生成','legal_steps':'可选滚的采样步','light_while_roll_legal':'可滚时选轻击',
                    'requests':'请求翻滚','confirmed':'请求后确认滚动动画'}
            evidence['火焰枪子弹']= {label:sum(g['flame_spear_roll'].get(key,0) for g in games)
                                  for key,label in labels.items()}
        return evidence
    except (OSError,ValueError,KeyError,TypeError):
        return {}


def post(kind,details,advice,*,attention):
    stamp=time_ns()
    report=dict(kind=kind,time_ns=stamp,attention=attention,details=details,deepseek=advice)
    desk.save(HOME/'reports'/f'{stamp}.json',report)
    desk.save(HOME/'latest.json',report)
    if attention:desk.save(HOME/'attention.json',report)
    return report


def review(result,measured,options,*,comparison,reason=None):
    from collections import Counter
    from hashlib import sha256
    key=sha256((str(Path(result['exam']).resolve())+measured['review_version']).encode()).hexdigest()
    receipt=HOME/'panels'/(key+'.json')
    if receipt.exists():return desk.read(receipt).get('deepseek')
    oldpath=HOME/'opponents'/(result['opponent_sha']+'.json')
    old=desk.read(oldpath) if oldpath.exists() else {}
    games=measured['games']
    lights=sum(g['observed_lights'] for g in games)
    stationary=sum(g['stationary_followups'] for g in games)
    by_kind=Counter(k for g in games for k in {c['kind'] for c in g['cases']})
    ratio=stationary/max(lights,1)
    repeated=sorted(k for k,n in by_kind.items() if n>=2)
    from scripts.desk.tactical_review import poke_dominates
    scored=all(g['accounted'] for g in games) and len(games)==6
    dominated=poke_dominates(games)
    same=old.get('protocol')==measured['protocol']
    consecutive=(old.get('consecutive',0)*same+1) if scored and dominated else 0
    hold=bool(consecutive>=3 and result.get('chain') and not result.get('selfplay'))
    oldratio=old.get('reported_ratio',ratio)
    kind=('连续三份同条件考卷以原地续刺为主，暂停该路线' if hold else '候选待独立复测' if options else reason if reason else '首次六场抽查' if not old else
          '首个同条件PPO前后对照' if comparison and not old.get('reported_comparison') else
          '战术跨局出现' if repeated and repeated!=old.get('repeated') else
          '重复打法与对局成绩同时改善' if repeated and result['outcomes'].get('win',0)>=old.get('wins',0)+2 else
          '连续三次抽查仍以连戳为主' if not result.get('selfplay') and consecutive and consecutive%3==0 else
          '原地续刺占比变化' if not result.get('selfplay') and abs(ratio-oldratio)>=.15 else None)
    if result.get('selfplay') and not options and not reason:
        # Most recent-model opponents have a new hash each time. A new hash by
        # itself says nothing about progress and need not wake the reviewer.
        if not same or kind in ('首次六场抽查','首个同条件PPO前后对照'):
            kind=None
    details=dict(模型=result['version'],对手=result.get('opponent_version'),场数=len(games),
        胜负=dict(Counter(g['outcome'] for g in games)),确认轻击=lights,原地续刺=stationary,
        原地续刺占比=round(ratio,3),有各打法的独立局数=dict(by_kind),
        已核对的反击动画=dict(Counter(anim for g in games for _,anim in
                            {(c['action_id'],c['own_animation']) for c in g['cases']})),
        场均净伤害=round(sum(g['damage_dealt']-g['damage_taken'] for g in games)/len(games),1),
        伤害已对账=all(g['accounted'] for g in games),
        后滚后发生什么=dict(sum((Counter(g.get('backroll_opportunities',{})) for g in games),Counter())),
        有配对对照=comparison,可提名打法=options,连戳为主=dominated,同条件连续次数=consecutive)
    if all('retreats' in g for g in games):
        details['双方实际拉开距离的动作']={label:dict(sum((Counter(g['retreats'][role]) for g in games),Counter()))
                                      for role,label in (('self','房主'),('enemy','陪练'))}
    if all('running_attacks' in g and 'guard_cancel_light' in g for g in games):
        details['逐局技法核对']=[
            dict(胜负=g['outcome'],跑攻完整观察=len(g['running_attacks']),
                 对手跑攻后摇无换血命中=sum(bool(x['clean_recovery_hits']) for x in g['running_attacks']),
                 后滚实际拉开=len(g['backroll_spacing']),
                 拉开期间未承伤=sum(r['damage_during']==0 for r in g['backroll_spacing']),
                 防御取消后轻击确认=dict(Counter(x['kind'] for x in g['guard_cancel_light'])),
                 防御取消后轻击净命中=(dict(Counter(x['kind'] for x in g['guard_cancel_light'] if x['clean_hit']))
                               if all('clean_hit' in x for x in g['guard_cancel_light']) else None)) for g in games]
    if all('spacing_waits' in g for g in games):
        details['拉开后逐局选择']=[dict(胜负=g['outcome'],后滚后的结果=dict(Counter(x['status'] for x in g['spacing_waits'])),
            等待秒=[x['wait_s'] for x in g['spacing_waits']],打空后按第一刀=sum(h['pressed_after_miss'] for h in g['first_light_whiff_hits']),
            看见起手提前按第一刀=sum(not h['pressed_after_miss'] for h in g['first_light_whiff_hits'])) for g in games]
    from .desk_metrics import fractional_exchange
    net = fractional_exchange(games,'opening_max_hp')
    if net is not None:
        details['场均血量比例净收益'] = round(net,3)
        details['逐局胜负和净削血比例']=[(g['outcome'],round(fractional_exchange([g],'opening_max_hp'),3)) for g in games]
    hits=[hit for game in games for hit in game.get('first_light_whiff_hits',[])]
    if hits:
        labels={True:'时机偏好开启并选择停步轻击',False:'其他第一刀',None:'来源未核实'}
        details['第一刀抓空招时的执行条件']=dict(Counter(
            labels[hit.get('timing_preference_on_stop_light')] for hit in hits))
    if all('close_exchanges' in g for g in games):
        details['换血与动作选择']=dict(sum((Counter({k:v for k,v in g['close_exchanges'].items()
                     if k!='ordinary_light_reset'}) for g in games),Counter()))
        details['普通轻击后防御重置选择']=dict(sum((Counter(g['close_exchanges']['ordinary_light_reset'])
                                                for g in games),Counter()))
    if hold:
        # The native batch and frozen exam have already closed. The desk
        # commits this result, then its normal guard parks before more sampling.
        from . import desk_session
        details['恢复检查点']=result['checkpoint']
        state=desk.read(desk_session.CURRENT)
        if state.get('chain')==result['chain'] and not state.get('ended'):
            try:
                with (desk.ROOT/'runs/PAUSE').open('x',encoding='utf8') as f:
                    f.write('DS: stationary thrusts in three matched exams; '+result['chain'])
            except FileExistsError:pass
    advice=None
    if kind:
        event=dict(event=kind,**details,要求='一句话告诉上级观察到的行为、下一步；胜负由训练台显示，不要重算或重述比分。')
        try:advice=desk.desk_assistant.advise(desk.KEY,event,['continue_training','nominate_tactic'] if options else ['continue_training'])
        except Exception as exc:advice=dict(action='continue_training',error=desk.desk_assistant.failure_reason(exc))
        post(kind,details,advice,attention=True)
    desk.save(receipt,dict(kind=kind,details=details,deepseek=advice))
    desk.save(oldpath,dict(repeated=repeated,consecutive=consecutive,protocol=measured['protocol'],reported_ratio=ratio if kind else oldratio,
                          wins=result['outcomes'].get('win',0),reported_comparison=comparison or old.get('reported_comparison',False)))
    return advice

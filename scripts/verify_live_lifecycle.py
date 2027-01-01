"""Scripted P0 attacks, final HP edge, paired death/reset and fresh restart evidence."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pvpbot2.local_game import LocalGame
from pvpbot2.partner import Partner
from pvpbot2.input_runtime import ActionRequest
from pvpbot2.trajectory import CombatFrame,SampledAction,TrajectoryRecorder,RewardConfig
from pvpbot2.game_semantics import verify_game_semantics


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--fights',type=int,default=2)
    p.add_argument('--measure-new-mod',action='store_true',
        help='Collect raw combat/death evidence without crediting inferred terminal HP.')
    args=p.parse_args();out=ROOT/'runs'/args.run_id
    if out.exists():raise RuntimeError('new run ID required')
    out.mkdir(parents=True)
    game_semantics=({'enabled':False,'verified':False,'measurement':'new mod raw HP and animations only'}
                    if args.measure_new_mod else verify_game_semantics(ROOT))
    (out/'game_semantics.json').write_text(json.dumps(game_semantics,ensure_ascii=False,indent=2),encoding='utf-8')
    local=LocalGame(ROOT,out/'learner',capture=True)
    partner=Partner(ROOT,args.run_id,on_failure=local.stop)
    local.on_failure=partner.revoke_lease
    report=dict(kind='scripted_p0_no_policy_training',run_id=args.run_id,rounds=[],started_wall=time.time())
    events=(out/'lifecycle.jsonl').open('w',encoding='utf-8',buffering=1)
    def emit(event,**data):events.write(json.dumps(dict(event=event,at=time.perf_counter(),**data),ensure_ascii=False)+'\n')
    def wait(predicate,timeout=30):
        deadline=time.perf_counter()+timeout
        while not predicate():
            if time.perf_counter()>deadline:raise TimeoutError('paired condition timed out: '+str(partner.latest and partner.latest['phase']))
            partner.check();local.tick()
        return local.row
    def prepare(initial=False):
        seq=partner.command('prepare',{'max_movement_s':0})
        local.start_maintenance('prepare',target_distance=1.2 if initial else None)
        wait(lambda:local.maintenance_done() and partner.reached(seq,{'ready'}))
        emit('paired_prepared',local=local.finish_maintenance(),partner=partner.latest.get('maintenance_proof'))
    def reset_pair():
        barrier=f'{args.run_id}:{partner.round}:both_ready'
        seq=partner.command('reset',{'barrier_id':barrier})
        local.start_maintenance('reset')
        wait(lambda:local.maintenance_done() and partner.reached(seq,{'reset_ready'}))
        reset=local.finish_maintenance()
        wait(lambda:all(s['hp']==s['max_hp'] and not any(s.get(k) in {55200,50210,50180,60502} for k in ('animation_a','animation_b')) for s in local.row['slots']),timeout=8)
        emit('paired_reset_ready',local_reset=reset,partner_proof=partner.latest.get('maintenance_proof'),first_fresh_sequence=local.row['sequence'])
    ledger=TrajectoryRecorder(output=out/'transitions.jsonl',max_gap_s=.075,
        reward=RewardConfig(verified_mod_terminal_settlement=game_semantics['enabled'],
                            mechanism_id=game_semantics.get('mechanism_id')))
    try:
        partner.start(capture=True,max_seconds=240)
        local.start();wait(lambda:partner.latest is not None,timeout=20)
        prepare(True)
        # Initial world state may include manual/prior diagnostic damage.
        reset_pair()
        for fight in range(args.fights):
            local_attacks=fight%2==0
            seq=partner.command('opponent',dict(style='passive' if local_attacks else 'continuous_light',
                duration_s=90,tail_s=2,start_delay_range_s=[.6,.6],interval_range_s=[.9,.9]),next_round=True)
            wait(lambda:partner.reached(seq,{'opponent'}))
            local.resume();row=local.tick();started=time.perf_counter();previous=row;next_attack=started
            episode_id=f'{args.run_id}:fight{fight+1}'
            ledger.begin_episode(CombatFrame.from_sample(row,episode_id=episode_id,mode='combat'),policy_version='p0_script')
            result=dict(fight=fight+1,attacker='learner' if local_attacks else 'partner',
                first_observation=row['sequence'],started=started,damage_dealt=0,damage_taken=0,attacks=0)
            emit('fresh_round_started',**result)
            while time.perf_counter()-started<90:
                partner.check();now=time.perf_counter()
                tactic=0
                if local_attacks and now>=next_attack:
                    tactic=2
                    local.runtime.submit(ActionRequest(f'p0-{fight}-{result["attacks"]}',tactic=2,policy_version='p0_script'))
                    result['attacks']+=1;next_attack=now+.9
                # A fixed diagnostic script has log(1)=0, not a missing PPO
                # probability. Its only permitted choice is its actual request.
                mask=[False]*16
                for index in (0,9,12+tactic):mask[index]=True
                action=SampledAction(f'{episode_id}:{previous["sequence"]}',ledger.current.sample_id,now,
                    (0,0,tactic),0.,tuple(mask),'p0_script')
                row=local.tick(strict=True)
                hp=[s['hp'] for s in row['slots']];before=[s['hp'] for s in previous['slots']]
                frame=CombatFrame.from_sample(row,episode_id=episode_id,mode='combat')
                transition=ledger.record(action,frame)
                if not transition.trainable:raise RuntimeError('HP ledger: '+str(transition.interruption_reason))
                dealt=sum(e.amount for e in transition.hp_events if e.actor=='enemy' and e.kind=='damage' and e.scope=='combat')
                taken=sum(e.amount for e in transition.hp_events if e.actor=='self' and e.kind=='damage' and e.scope=='combat')
                result['damage_dealt']+=dealt;result['damage_taken']+=taken
                if dealt or taken or hp!=before:emit('hp_edge',sequence=row['sequence'],hp_before=before,hp_after=hp,dealt=dealt,taken=taken)
                death=[i for i,value in enumerate(frame.dead) if value]
                if death:
                    result.update(terminal_at=row['read_ended'],terminal_sequence=row['sequence'],final_hp=hp,
                        reward_ledger_hp=[frame.self_hp,frame.enemy_hp],dead_slots=death,
                        terminal_hp_complete=not transition.terminal_hp_incomplete)
                    emit('terminal_after_hp_edge',**result)
                    local.pause();seq=partner.command('idle')
                    wait(lambda:partner.reached(seq,{'idle','terminal'}),timeout=5)
                    emit('paired_stopped_after_terminal',sequence=local.row['sequence'])
                    break
                previous=row
            else:raise TimeoutError('scripted stationary target did not reach a death boundary')
            report['rounds'].append(result)
            tail_dead=set(death)
            def death_complete():
                tail_dead.update(i for i,s in enumerate(local.row['slots']) if s['hp']<=0 or 60502 in (s['animation_a'],s['animation_b']))
                return tail_dead.issubset(local.death_seen) and not any(60502 in (s['animation_a'],s['animation_b'],
                    s.get('animation_internal_id') if s.get('animation_clock_observed') else None) for s in local.row['slots'])
            wait(death_complete,timeout=20)
            result['all_dead_slots']=sorted(tail_dead)
            prepare(False)
            reset_pair()
            result['reset_ready_at']=local.row['read_ended'];result['death_to_reset_s']=result['reset_ready_at']-result['terminal_at']
            emit('death_to_reset_elapsed',death_to_reset_s=result['death_to_reset_s'])
            local.death_seen.clear()
        report['complete']=True
    except BaseException as exc:
        report.update(complete=False,error=repr(exc));emit('failure',error=repr(exc));local.stop('p0_lifecycle_failed')
    finally:
        local.stop('p0_lifecycle_scope_end')
        report['partner_stop']=partner.close()
        try:local.close()
        except Exception as exc:report['local_close_error']=repr(exc)
        report['ended_wall']=time.time();events.close()
        (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=True,indent=2))
    if not report.get('complete'):raise SystemExit(1)


if __name__=='__main__':main()

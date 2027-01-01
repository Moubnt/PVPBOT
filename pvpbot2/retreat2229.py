"""Bounded peer-only movement probes for the measured DEN square, no input ownership."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import time
from zipfile import ZIP_STORED, ZipFile, ZipInfo

STYLE = 'mirror_breakaway_v1'
VERSION = 'mirror-retreat-2229-v1'
EXAM = dict(style=STYLE, version=VERSION)
MODES = ('back_walk', 'back_right_walk', 'back_sprint', 'diagonal_sprint')
SCHEDULES = ('cycle', *MODES)
FLOOR = -2.56197
HALF = 9.66
SCALE = 2.**-.5
# Measured in X+iZ: held D at lock gave negative transverse displacement
# on all three arms checked. Observation feature names do not define keys.
AXES = (0, 1, 1j, -1, -1j, (1+1j)*SCALE, (-1+1j)*SCALE,
        (-1-1j)*SCALE, (1-1j)*SCALE)


def archive_bytes(mode='cycle'):
    if mode not in SCHEDULES:
        raise ValueError('unsupported pursuit probe')
    identity = dict(rule=EXAM, kind='evaluation_only', learner_data=False, policy_weights=False,
                    mode=mode, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_STORED) as z:
        item = ZipInfo('rule.json')
        item.create_system = 0
        z.writestr(item, json.dumps(identity, sort_keys=True).encode())
    return stream.getvalue()


def load_exam(root, path, manifest, equipment, **kwargs):
    from .full_opponent_backend import FullOpponentBackend
    from .full_opponent_resources import FullOpponentResources
    mode = manifest['retreat_mode']
    raw = archive_bytes(mode)
    digest = sha256(raw).hexdigest()
    b = manifest['backend_options']
    if (manifest.get('rule_opponent') != EXAM or manifest.get('script_only') is not True
            or manifest.get('evaluation_only') is not True or manifest.get('learning') is not False
            or 'paired_sampling' in manifest or manifest['decision_period_s'] != 1/30
            or b['movement_decision_seconds'] != 1/30 or b['far_forward_direction_limit'] is not None
            or b['sprint_cadence_mode'] != 'hold_dwell' or b['sprint_decision_seconds'] < 1.4
            or not all(b[k] for k in ('sprint_attack_direction_gate', 'animation_action_contract',
                                      'roll_timing_gate', 'roll_attack_animation_gate', 'sprint_turn_guard'))
            or manifest['weights_sha256'] != digest or path.with_name('model.zip').read_bytes() != raw
            or manifest['source'] != dict(kind='evaluation_only', policy_version=VERSION,
                                          model_zip_sha256=digest)):
        raise ValueError('retreat probe contract mismatch')
    output = Path(root)/'runs/frozen_adapter_cache'/kwargs['manifest_sha256'][:16]
    adapter = FullOpponentBackend(root, output/'retreat', manifest, rule=RetreatOpponent(mode))
    if list(adapter.backend.action_space.nvec) != manifest['normalization']['action_dimensions']:
        raise ValueError('expected full peer tactic layout')
    kwargs['verification'].update(cpu_only=True, learning=False, shape_verified=True,
        normalization_verified=True, script_only=True, actor_loaded=False, evaluation_only=True,
        load_seconds=time.perf_counter()-kwargs['verification']['load_started_at'])
    resources = FullOpponentResources(adapter, equipment, **kwargs)
    resources.adapters = {STYLE: adapter}
    resources._public_metadata.update(full_policy_schema=manifest['schema'],
                                      decision_period_s=adapter.period_s, coverage_catalog={})
    return resources


def edge(z):
    return max(abs(z.real), abs(z.imag))


class RetreatOpponent:
    """Use one profile per real reset. Recovery paths are never scored as withdrawal."""
    use_combat_view = True

    def __init__(self,mode='cycle'):
        if mode not in SCHEDULES:
            raise ValueError('unsupported pursuit probe')
        self.schedule = mode
        self.config = dict(EXAM)
        self.index = -1
        self.counts = Counter()

    def reset(self, *, seed, round_id, emit):
        self.index += 1
        self.emit, self.round_id, self.row = emit, round_id, None
        self.mode = MODES[self.index % len(MODES)] if self.schedule=='cycle' else self.schedule
        self.counts = Counter()
        self.closing = self.resting = False
        self.last_dir = 0
        self.last_phase = None
        self.last_world = 0j

    def observe(self, row, manager):
        self.row = row

    def snapshot(self):
        return dict(version=VERSION, mode=getattr(self, 'mode', None),
                    round_index=self.index+1, counts=dict(self.counts), learning=False)

    def choose(self, backend, mask, *, now):
        row = self.row
        me, foe = row['slots'][:2]
        held = 'space' in row['input']['held']
        # Only game-local observations. Abort on an unexpected coordinate frame.
        for s in (me, foe):
            if not (s.get('valid') and abs(s['position_y']-FLOOR) < .46
                    and abs(s['position_x']) < HALF and abs(s['position_z']) < HALF):
                raise ValueError('retreat probe outside measured arena')
        pos = complex(me['position_x'], me['position_z'])
        delta = complex(foe['position_x'], foe['position_z']) - pos
        distance = abs(delta)
        allowed = [i for i in range(9) if mask[i]]
        if not allowed or not mask[9] or not mask[12]:
            raise ValueError('unexpected retreat action layout')
        idle = 0 if mask[0] else allowed[0]
        run = False
        if not (me.get('locked') and me.get('lock_target_observed')
                and me.get('lock_target_handle') == foe.get('local_id') and distance > .10):
            direction, phase = idle, 'lock_wait'
        else:
            axis = delta/distance
            diagonal = self.mode in ('back_right_walk','diagonal_sprint')
            sprint = self.mode in ('back_sprint','diagonal_sprint')
            st = me.get('stamina_raw')
            if not isinstance(st, (int,float)) or not math.isfinite(st):
                st = 0.
            self.resting = st < (80 if self.resting else 35)
            self.closing = distance > (4.6 if self.closing else 9.)
            vectors = [axis*d for d in AXES]
            def lane(i):
                # Runway towards the opposite inner rail, with 1.6m reserved
                # for drift. A near-wall spawn may only move in from the edge.
                z = vectors[i]
                if not i:
                    return 0.
                t = min((8.0-math.copysign(1.,u)*x)/abs(u)
                        for u,x in ((z.real,pos.real),(z.imag,pos.imag)) if abs(u)>1e-6)
                if edge(pos) > 8 and edge(pos+z*.6) >= edge(pos)-.10:
                    return 0.
                return max(0., t)
            lanes = [lane(i) for i in range(9)]
            def quality(d):
                end = pos + vectors[d]*3.2
                inertia = (self.last_world.conjugate()*vectors[d]).real
                return (min(11.,lanes[d]) - .52*edge(end) - .22*abs(end)
                        + 2.*inertia + (1.2 if self.last_dir==d else 0.))
            def best(candidates,minimum):
                eligible=[i for i in candidates if mask[i] and lanes[i]>=minimum]
                return max(eligible,key=quality,default=None)
            # Immediately resume the test when a lane opens. Never try to
            # push directly through a chasing player while against a wall.
            preferred = (7,6) if diagonal else (3,)
            curve = (3,) if diagonal else (7,6)
            minimum = (1.9 if sprint else 1.25) if self.last_phase=='retreat' else (3.2 if sprint else 2.)
            direction = best(preferred,minimum)
            phase = 'retreat'
            if self.closing:
                phase = 'reset_gap'
                direction = best((1,5,8),2.)
            elif direction is None:
                direction, phase = best(curve,1.8), 'bend'
            if direction is None:
                # Tangent first. A diagonal approach is an escape lane only
                # if the pursuit axis still points directly into the rail.
                direction, phase = best((4,2,8,5),1.8), 'recenter'
            if direction is None and edge(pos)>8.:
                # At an exact corner, the only inward diagonal can run through
                # the attacker. Slide down either rail until a lane opens.
                def progress(i):
                    p = pos+vectors[i]*1.25
                    return abs(pos)-abs(p) if edge(p)<=edge(pos)+.02 else -1.
                tangents=[i for i in (4,2,8,5) if mask[i] and progress(i)>0.]
                direction = max(tangents, key=progress, default=None)
            if direction is None:
                direction, phase = idle,'cadence_wait'
            run = (not self.resting and (sprint and phase in ('retreat','bend')
                   or phase=='recenter' and lanes[direction]>=3.5))
            if phase=='cadence_wait':
                run=held
            if direction:
                self.last_world = vectors[direction]
        self.last_phase, self.last_dir = phase, direction
        sprint_action = (1 if run and not held and mask[10] else
                         2 if not run and held and mask[11] else 0)
        action = (direction, sprint_action, 0)
        self.counts[phase] += 1
        self.emit(dict(event='retreat2229_decision', version=VERSION, round_id=self.round_id,
                       sequence=row['sequence'], observed_at=now, mode=self.mode, phase=phase,
                       action=action, distance_m=round(distance,4), extent_m=round(edge(pos),4),
                       sprint_held=held, learning=False, opponent_private=True,
                       exclude_from_policy_inputs=True))
        return action

"""Opt-in, bounded replacement of an entire slot with a fresh read by the same sampler."""
import re
import time

_LIMIT_S = .0015
_RACE = re.compile(r'animation clock ring indices are inconsistent: read=(\d+), write=\1$')
_CHANGED = 'animation clock buffer or indices changed during reading'


def primary_pair(reader, started, *, clock=time.perf_counter):
    """One extra read at most. Never reconstruct or interpolate an animation."""
    slots = []
    evidence = None
    for idx in (0, 1):
        begin = clock()
        data = reader.read_slot(idx).to_dict()
        end = clock()
        err = data.get('read_errors') or {}
        why = err.get('animation_clock') or ''
        if (evidence is None and why and not data.get('animation_clock_observed')
                and len(err) == 1 and data.get('valid') and data.get('slot') == idx
                and data.get('local_id') not in (None, 0) and data.get('name')
                and (_RACE.search(why) or why.endswith(_CHANGED))):
            evidence = dict(slot=idx, first_error=why, first_begin=begin, first_end=end,
                            first_animation=[data.get('animation_a'), data.get('animation_b')],
                            first_hp=data.get('hp'), result='budget')
            second = clock()
            if second - started <= _LIMIT_S:
                fresh = reader.read_slot(idx).to_dict()
                done = clock()
                evidence.update(retry_begin=second, retry_end=done, extra_s=done-second)
                if any(fresh.get(k) != data.get(k) for k in ('slot', 'name', 'local_id', 'max_hp')):
                    raise RuntimeError('identity changed during observed animation clock retry')
                # Preserve a complete read with an unknown clock when the second
                # attempt failed. Never copy individual fields across attempts.
                if (fresh.get('valid') and not fresh.get('read_errors')
                        and fresh.get('animation_clock_observed') and fresh.get('animation_clock_status') == 'observed'):
                    evidence['result'] = 'fresh'
                    data, begin, end = fresh, second, done
                else:
                    evidence.update(result='unknown', retry_errors=fresh.get('read_errors'))
        data.update(read_started=begin, read_ended=end, sample_started=begin, sample_ended=end)
        slots.append(data)
    return slots, evidence

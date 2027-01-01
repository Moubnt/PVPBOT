from scripts.desk import whiff_audit


def test_melee_window_distances_require_continuous_observation_and_exclude_bullets(monkeypatch):
    entry = {'attack_windows':[{'start_seconds':.10, 'end_seconds':.18}], 'bullet_spawn_windows':[]}
    monkeypatch.setattr(whiff_audit, 'entry', lambda animation: entry)
    frames = [
        (at, 'game', distance, {'observed': True, 'internal_id': 7, 'elapsed_s': at}, True)
        for at, distance in [(0, 18), (.06, 17), (.10, 16), (.15, 15), (.19, 17)]
    ]
    measure = whiff_audit.active_melee_distances
    assert measure(frames, 0, 7, .19) == {'min_m':15, 'max_m':16, 'samples':2}
    assert measure(frames, 2, 7, .19) is None
    assert measure(frames, 0, 7, .15) is None
    assert measure(frames[:1] + frames[3:], 0, 7, .19) is None
    entry['bullet_spawn_windows'] = [{}]
    assert measure(frames, 0, 7, .19) is None

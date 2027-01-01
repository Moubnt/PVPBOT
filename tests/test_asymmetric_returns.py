import numpy as np

from scripts.desk.outcome_estimates import transfer_support


def test_higher_hp_human_exact_trade_and_empty_edge_do_not_teach_advantage():
    # Equal physical damage would look profitable at 2887 vs 2612 HP.
    gain, loss = 315 / 2612, 315 / 2887
    d = dict(
        hp=np.array([[2887, 2612]] * 4 + [[2612, 2887], [2612, 2612], [2887, 2612]]),
        human=np.array([True] * 4 + [False, True, False]),
        side=np.array([1, 1, 1, 1, 0, 1, 1]),
        origin=np.array(['physical_edge', 'observed_movement_or_wait',
                         'observed_movement_or_wait', 'physical_edge',
                         'host_decision', 'physical_edge', 'recorded_frozen_decision']),
        actions=np.array([[0, 0, 2], [0, 0, 0], [3, 1, 0], [0, 0, 3],
                          [0, 0, 2], [0, 0, 2], [0, 0, 2]]),
        damage=np.array([[[gain, 0], [gain, loss], [gain, 2 * loss]]] * 7),
        valid=np.ones((7, 3), dtype=bool),
    )
    d['valid'][3, 0] = False
    before = {k: v.copy() for k, v in d.items()}
    valid, audit = transfer_support(d)
    assert valid.tolist() == [
        [True, False, True], [False] * 3, [True, False, True],
        [False, False, True], [True] * 3, [True] * 3, [True] * 3,
    ]
    assert audit == dict(higher_hp_human_rows=4, unconfirmed_stationary_rows=1,
                         excluded_positive_exchange_horizons=3)
    assert all(np.array_equal(before[k], d[k]) for k in before)

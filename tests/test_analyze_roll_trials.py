"""Synthetic timeline checks for offline measurements; no game or learning."""
from copy import deepcopy
import json

from scripts.analyze_roll_trials import analyze_run, analyze_window


class Frames:
    def describe(self, identifier, phase):
        return {"animation_known": identifier in (10000000, 27110, 27032000),
                "labels": ["Attack"] if identifier == 27032000 else [],
                "attack_windows": [{"start_seconds": .1, "end_seconds": .2}] if identifier == 27032000 else [],
                "bullet_spawn_windows": [], "table_id": str(identifier)}


def row(now, own_id=10000000, own_phase=.1, enemy_id=10000000, enemy_phase=.1, public_id=10000000):
    def slot(index, identifier, phase):
        return dict(valid=True, local_id=index+1, sample_ended=now, hp=100, max_hp=100,
                    animation_internal_id=identifier, animation_clock_observed=True,
                    animation_clock_status="observed", animation_elapsed_seconds=phase,
                    animation_duration_seconds=2., animation_a=public_id, animation_b=public_id,
                    position_x=float(index), position_z=0., stamina_raw=90, max_stamina=100)
    return dict(read_ended=now, sequence=round(now*20), external_gap=False,
                slots=[slot(0, own_id, own_phase), slot(1, enemy_id, enemy_phase)])


def test_internal_onset_and_same_id_restart_ignore_delayed_public_ids():
    rows = [row(1.), row(1.05, 27110, .03), row(1.1, 27110, .1, public_id=27110),
            row(1.15, 27110, .02), row(1.2, 27110, .07, public_id=27110)]
    result = analyze_window(rows, Frames())
    assert result["actual_roll_count"] == 2
    assert [event["kind"] for event in result["roll_onsets"]] == ["animation_entry", "same_id_restart"]
    assert result["roll_onsets"][0]["public_clock_match"] is False
    assert result["invalid_clock_frames"] == [0, 0]


def test_existing_animation_and_unknown_gap_are_censored_not_new_rolls():
    rows = [row(1., 27110, .3), row(1.05, 27110, .35), row(1.2, 27110, .5)]
    result = analyze_window(rows, Frames())
    assert result["actual_roll_count"] == 0
    assert result["censored_roll_or_attack_entries"][0] == 2
    assert result["animation_observation_complete"] is False and result["enemy_blank_observation"] == "unknown"


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record)+"\n" for record in records), encoding="utf-8")


def fixture_run(root):
    events, episodes, transitions, samples = [], [], [], []
    for kind, beginning in (("noop", 1.), ("random", 2.)):
        identifier = kind+"-trial"
        events += [dict(event="execution_mode", mode="evaluation", policy_kind=kind, policy_version=0,
                        evaluation_seed=93, at=beginning-.1),
                   dict(event="episode_started", episode_id=identifier, started_at=beginning, at=beginning)]
        episodes.append(dict(episode_id=identifier, started_at=beginning, ended_at=beginning+.1, steps=2,
                             stage="A_roll", policy_version=0, roll_requests=0, damage_taken=7))
        samples += [row(beginning), row(beginning+.05, enemy_id=27032000, enemy_phase=.03),
                    row(beginning+.1, enemy_id=27032000, enemy_phase=.13)]
        for step in range(2):
            transitions.append(dict(event="transition", transition_id=f"{identifier}:{step}", trainable=True,
                before=dict(episode_id=identifier, sampled_at=beginning+.05*step),
                after=dict(episode_id=identifier, sampled_at=beginning+.05*(step+1)),
                action=dict(sampled_action=[0,0,0], sampled_at=beginning+.05*step+.01),
                hp_events=[dict(actor="self", kind="damage", scope="combat", amount=7, source="hp_micro"),
                           dict(actor="self", kind="healing", scope="reset", amount=20)] if step else []))
    write_jsonl(root/"events.jsonl", events)
    write_jsonl(root/"episodes.jsonl", episodes)
    write_jsonl(root/"transitions.jsonl", transitions)
    write_jsonl(root/"learner/samples.jsonl", samples)
    return transitions


def test_same_model_version_distinct_evaluation_policies_and_damage_sources(tmp_path):
    fixture_run(tmp_path)
    result = analyze_run(tmp_path, Frames())
    assert {group["policy_kind"] for group in result["groups"]} == {"noop", "random"}
    assert len(result["groups"]) == 2
    for group in result["groups"]:
        assert group["policy_version"] == 0 and group["comparable_trials"] == 1
        assert group["damage_taken_per_trial"]["mean"] == 7
        assert group["attack_trials"] == 1 and group["observed_blank_trials"] == 0
        assert group["active_phase_mean_distance_per_trial"]["mean"] == 1
    assert result["comparability"]["request_frequency_alone_proves_match"] is False


def test_untrainable_edge_excludes_false_zero_damage_success(tmp_path):
    transitions = fixture_run(tmp_path)
    transitions[1]["trainable"] = False
    write_jsonl(tmp_path/"transitions.jsonl", transitions)
    result = analyze_run(tmp_path, Frames())
    trial = result["trials"][0]
    assert trial["damage_complete"] is False and trial["no_damage_observed"] is None
    assert trial["comparable"] is False

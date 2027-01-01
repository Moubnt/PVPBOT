"""GPU demonstration fitting of new full-tactic parameters, with optional old head.

This is supervised demonstration fitting, never PPO or game-ability evidence.
Importing or --help does not load a model, allocate CUDA, or operate a device.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state, restore_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.full_tactic_policy import (
    ACTION_DIMS, GUARD_RESET_FEATURE, REQUIRED_FEATURE, AppendTacticHead, validate_full_tactic_schema,
    HEAD_LAYOUT_V1, HEAD_LAYOUT_V2,
)
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.policy_training_scope import apply_saved_training_scope
from scripts.train_live import prepare_full_tactics_checkpoint, source_manifest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rng_fingerprint(state):
    """Compare RNG values without consuming randomness or pickle storage IDs."""
    def canonical(value):
        if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
        if isinstance(value,np.ndarray):
            return {'dtype':str(value.dtype),'shape':list(value.shape),
                    'sha256':hashlib.sha256(value.tobytes()).hexdigest()}
        if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [canonical(v) for v in value]
        if isinstance(value,np.generic):return value.item()
        return value
    return hashlib.sha256(json.dumps(canonical(state),sort_keys=True).encode()).hexdigest()


def files(path):
    return {p.name: sha(p) for p in Path(path).iterdir() if p.is_file()}


def read_dataset(path):
    archive = Path(path).resolve()
    if archive.is_dir():
        archive = archive / "dataset.npz"
    manifest_path = archive.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    schema = manifest.get("schema")
    validate_full_tactic_schema(schema)
    if (manifest.get("demonstration_not_ppo") is not True or manifest.get("trusted_labels") is not True
            or not manifest.get("source_evidence")):
        raise ValueError("Manifest requires demonstration_not_ppo=true, trusted_labels=true and source_evidence")
    digest = sha(archive)
    if manifest.get("dataset_sha256") is not None and manifest["dataset_sha256"] != digest:
        raise ValueError("Demonstration dataset SHA256 mismatch")
    with np.load(archive, allow_pickle=False) as data:
        if set(data.files) != {"obs", "actions", "masks"}:
            raise ValueError("Dataset must contain exactly obs, actions and masks")
        obs, actions, masks = data["obs"], data["actions"], data["masks"]
    count = len(obs)
    if (count == 0 or obs.dtype != np.float32 or obs.shape != (count, schema["flat_shape"][0])
            or actions.dtype != np.int64 or actions.shape != (count, 3)
            or masks.dtype != np.bool_ or masks.shape != (count, sum(ACTION_DIMS))
            or not np.isfinite(obs).all()):
        raise ValueError("Require nonempty finite obs float32[N,D], actions int64[N,3], masks bool[N,27]")
    offset = 0
    for column, size in enumerate(ACTION_DIMS):
        segment = masks[:, offset:offset + size]
        if ((actions[:, column] < 0).any() or (actions[:, column] >= size).any()
                or not segment.any(axis=1).all()
                or not segment[np.arange(count), actions[:, column]].all()):
            raise ValueError("Demonstration action must be legal in every recorded marginal mask")
        offset += size
    tail = obs[:, schema["prefix_dimension"]:]
    bounds = np.asarray(schema["feature_bounds"], np.float32)
    if (tail < bounds[:, 0]).any() or (tail > bounds[:, 1]).any():
        raise ValueError("Demonstration appended features exceed their saved bounds")
    for name in (REQUIRED_FEATURE, GUARD_RESET_FEATURE):
        if name in schema["appended_names"]:
            values = tail[:, schema["appended_names"].index(name)]
            if not np.isin(values, (0., 1.)).all():
                raise ValueError(f"{name} must be an observed boolean")
    provenance = {"path": str(archive), "sha256": digest, "manifest_path": str(manifest_path),
                  "manifest_sha256": sha(manifest_path), "manifest": manifest,
                  "rows": count, "trusted_labels": "caller_attestation_not_independent_label_verification"}
    return obs, actions, masks, provenance


def read_anchors(path, expected_schema):
    archive=Path(path).resolve()
    if archive.is_dir():archive=archive/'dataset.npz'
    manifest_path=archive.parent/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if (manifest.get('schema')!=expected_schema or manifest.get('anchor_not_ppo') is not True
            or manifest.get('fixed_real_observations') is not True or not manifest.get('source_evidence')):
        raise ValueError('Anchors require exact schema, anchor_not_ppo=true, fixed_real_observations=true and source_evidence')
    digest=sha(archive)
    if manifest.get('dataset_sha256') is not None and manifest['dataset_sha256']!=digest:
        raise ValueError('Anchor dataset SHA256 mismatch')
    with np.load(archive,allow_pickle=False) as data:
        if set(data.files) not in ({'obs','masks'},{'obs','actions','masks'}):
            raise ValueError('Anchor archive requires obs/masks, with optional ignored actions')
        obs,masks=data['obs'],data['masks']
    count=len(obs)
    if (count==0 or obs.dtype!=np.float32 or obs.shape!=(count,expected_schema['flat_shape'][0])
            or masks.dtype!=np.bool_ or masks.shape!=(count,sum(ACTION_DIMS)) or not np.isfinite(obs).all()
            or any(not segment.any(axis=1).all() for segment in np.split(masks,(9,12),axis=1))):
        raise ValueError('Anchors require finite float32[N,D] obs and legal bool[N,27] masks')
    tail=obs[:,expected_schema['prefix_dimension']:];bounds=np.asarray(expected_schema['feature_bounds'],np.float32)
    if (tail<bounds[:,0]).any() or (tail>bounds[:,1]).any():raise ValueError('Anchor appended features exceed saved bounds')
    for name in (REQUIRED_FEATURE,GUARD_RESET_FEATURE):
        if name in expected_schema['appended_names'] and not np.isin(tail[:,expected_schema['appended_names'].index(name)],(0.,1.)).all():
            raise ValueError(f'Anchor {name} must be an observed boolean')
    return obs,masks,{'path':str(archive),'sha256':digest,'manifest_path':str(manifest_path),
        'manifest_sha256':sha(manifest_path),'manifest':manifest,'rows':count,
        'real_observation_provenance':'caller_attestation_with_recorded_source_evidence',
        'labels_used':False}


def _row_fingerprints(obs, actions, masks):
    return [hashlib.sha256(o.tobytes()+a.tobytes()+m.tobytes()).hexdigest()
            for o,a,m in zip(obs,actions,masks)]


def retreat_path_supervision(obs, actions, masks, provenance):
    """Bind a partial BC objective to immutable merged, successful teacher rows.

    Only observed pre-attack retreat/turn/approach None loses its tactic label.
    Classification uses the full row fingerprint, never merged row order or a
    caller-supplied mask. Other demonstrations and attack-window None stay joint.
    """
    manifest = provenance['manifest']
    sources = manifest.get('source_evidence')
    if (manifest.get('initialization_scope') != 'explicit_immutable_concatenation'
            or manifest.get('duplicates_removed') is not False or not isinstance(sources,list)):
        raise ValueError('Retreat partial supervision requires verified immutable merged provenance')
    expected_rows, classifications, source_reports = Counter(), {}, []
    phases = {'retreating', 'turning', 'approaching'}
    for entry in sources:
        if not isinstance(entry,dict) or not all(k in entry for k in
                ('path','sha256','manifest_sha256','manifest','rows')):
            raise ValueError('Missing immutable merged source provenance')
        so,sa,sm,sp = read_dataset(entry['path'])
        if (sp['sha256'] != entry['sha256'] or sp['manifest_sha256'] != entry['manifest_sha256']
                or sp['manifest'] != entry['manifest'] or len(so) != entry['rows']
                or sp['manifest']['schema'] != manifest['schema']):
            raise ValueError('Merged source dataset/manifest hash, rows or schema mismatch')
        source_hashes = _row_fingerprints(so,sa,sm)
        expected_rows.update(source_hashes)
        source_manifest = sp['manifest']
        evidence = source_manifest.get('source_evidence')
        is_retreat = (source_manifest.get('split_by_whole_trial') is True
                      and source_manifest.get('observed_actions_masks_unchanged') is True)
        # Partial teacher provenance must not silently fall back to ordinary joint labels.
        if (not is_retreat and isinstance(evidence,list) and any(isinstance(e,dict) and
                ('archive_rows' in e or 'source_indices' in e) for e in evidence)):
            raise ValueError('Unverified retreat split provenance')
        bound = {}
        archive_rows = Counter()
        archive_reports = []
        if is_retreat:
            if not isinstance(evidence,list) or not evidence:
                raise ValueError('Retreat split requires archived whole-trial evidence')
            for group in evidence:
                required = ('source_manifest','source_manifest_sha256','attempts_sha256',
                            'trial','source_indices','archive_rows','rows')
                if not isinstance(group,dict) or not all(k in group for k in required):
                    raise ValueError('Incomplete retreat archive provenance')
                archive_manifest_path = Path(group['source_manifest']).resolve()
                if sha(archive_manifest_path) != group['source_manifest_sha256']:
                    raise ValueError('Retreat archive manifest SHA256 mismatch')
                ao,aa,am,ap = read_dataset(archive_manifest_path.parent)
                archive_manifest = ap['manifest']
                if (archive_manifest.get('technique') != 'retreat_run_heavy'
                        or archive_manifest.get('success_requires_full_Attack_window_and_nonnegative_chain_damage') is not True
                        or archive_manifest['schema'] != manifest['schema']):
                    raise ValueError('Unverified retreat technique or complete Attack-window contract')
                evidence_root = archive_manifest_path.parent.parent
                evidence_hashes = archive_manifest.get('source_evidence_sha256',{})
                for filename in ('source_samples.json','attempts.json','all_source_samples.npz'):
                    if sha(evidence_root/filename) != evidence_hashes.get(filename):
                        raise ValueError(f'Retreat {filename} SHA256 mismatch')
                if group['attempts_sha256'] != evidence_hashes['attempts.json']:
                    raise ValueError('Retreat split attempts SHA256 mismatch')
                samples = json.loads((evidence_root/'source_samples.json').read_text(encoding='utf-8-sig'))
                attempts = json.loads((evidence_root/'attempts.json').read_text(encoding='utf-8-sig'))
                sample_by_index = {row['index']:row for row in samples}
                accepted = archive_manifest.get('accepted_source_indices',[])
                indices, selected = group['source_indices'], group['archive_rows']
                if (len(sample_by_index) != len(samples) or len(accepted) != len(ao)
                        or len(indices) != group['rows'] or len(selected) != len(indices)
                        or len(set(indices)) != len(indices)
                        or any(type(i) is not int or not 0 <= i < len(ao) for i in selected)
                        or [accepted[i] for i in selected] != indices):
                    raise ValueError('Retreat archive/source index binding mismatch')
                matches = [a for a in attempts if a.get('trial') == group['trial']
                           and a.get('technique') == 'retreat_run_heavy'
                           and a.get('status') == 'success']
                if len(matches) != 1:
                    raise ValueError('Retreat split needs one verified successful whole trial')
                attempt = matches[0]
                if (attempt.get('complete_Attack_window_observed') is not True
                        or attempt.get('damage_dealt',0) <= 0 or attempt.get('net_damage',-1) < 0
                        or attempt.get('teacher_indices') != indices):
                    raise ValueError('Retreat trial incomplete or source rows do not cover its full chain')
                hashes = _row_fingerprints(ao,aa,am)
                for archive_row, source_index in zip(selected,indices):
                    row = sample_by_index.get(source_index,{})
                    phase = row.get('teacher_stage')
                    if (row.get('trial') != group['trial'] or row.get('role') != 'scripted_teacher'
                            or row.get('technique') != 'retreat_run_heavy'
                            or row.get('transition_completed') is not True or not row.get('action_id')
                            or phase not in phases | {'heavy_requested','attack_observed'}):
                        raise ValueError('Retreat row has unknown or unverified teacher phase/source')
                    movement_only = bool(aa[archive_row,2] == 0 and phase in phases)
                    record = {'movement_only':movement_only,'teacher_phase':phase,
                        'source_index':source_index,'trial':group['trial'],'action_id':row['action_id'],
                        'archive_path':ap['path'],'archive_sha256':ap['sha256'],
                        'archive_row':archive_row,'row_sha256':hashes[archive_row]}
                    key = hashes[archive_row]
                    if key in bound and bound[key]['movement_only'] != movement_only:
                        raise ValueError('Ambiguous retreat row supervision')
                    bound[key] = record
                    archive_rows.update([key])
                archive_reports.append({'path':ap['path'],'sha256':ap['sha256'],
                    'manifest_sha256':ap['manifest_sha256'],'evidence_sha256':evidence_hashes,
                    'trial':group['trial'],'rows':len(indices)})
            if archive_rows != Counter(source_hashes):
                raise ValueError('Retreat split rows differ from the verified source archive rows')
        for key in source_hashes:
            record = bound[key] if is_retreat else {'movement_only':False,'source_kind':'original_joint_demonstration'}
            if key in classifications and classifications[key]['movement_only'] != record['movement_only']:
                raise ValueError('Ambiguous mixed source row supervision')
            classifications[key] = record
        source_reports.append({'path':sp['path'],'sha256':sp['sha256'],
            'manifest_sha256':sp['manifest_sha256'],'rows':len(so),'retreat_phase_verified':is_retreat,
            'archives':archive_reports})
    merged_hashes = _row_fingerprints(obs,actions,masks)
    if expected_rows != Counter(merged_hashes):
        raise ValueError('Merged rows differ from their immutable source datasets')
    selected = np.array([classifications[key]['movement_only'] for key in merged_hashes],dtype=bool)
    if not selected.any() or (actions[selected,2] != 0).any():
        raise ValueError('No verified retreat path None rows in the merged dataset')
    indices = np.flatnonzero(selected).tolist()
    return selected, {'enabled':True,'dataset_sha256':provenance['sha256'],
        'manifest_sha256':provenance['manifest_sha256'],'source_verification':source_reports,
        'path_phases':sorted(phases),'rows':len(obs),'movement_only_rows':int(selected.sum()),
        'movement_only_indices':indices,
        'selected_row_provenance':[{'dataset_row':i,**classifications[merged_hashes[i]]} for i in indices],
        'retained_joint_None_indices':np.flatnonzero(~selected & (actions[:,2] == 0)).tolist(),
        'retained_joint_nonNone_indices':np.flatnonzero(actions[:,2] != 0).tolist(),
        'source_rows_actions_masks_unchanged':True,'selection_uses_full_row_fingerprints_not_merge_order':True,
        'attack_window_None_and_original_Guard_waits_remain_joint':True,
        'interpretation':'teacher path controls only, not a claim that tactical None is optimal; no PPO samples'}


def _supervised_log_prob(dist, actions, movement_only=None):
    joint = dist.log_prob(actions)
    if movement_only is None:
        return joint
    if movement_only.dtype != torch.bool or movement_only.shape != actions.shape[:1]:
        raise ValueError('Movement-only supervision requires one boolean per row')
    if (actions[movement_only,2] != 0).any():
        raise ValueError('Only verified path None can omit tactic supervision')
    movement = (dist.distributions[0].log_prob(actions[:,0])
                + dist.distributions[1].log_prob(actions[:,1]))
    return torch.where(movement_only,movement,joint)


def tactic_weights(labels,balance):
    counts=np.bincount(labels[:,2],minlength=ACTION_DIMS[-1])
    weights=(len(labels)/(int(np.count_nonzero(counts))*counts[labels[:,2]])
             if balance else np.ones(len(labels)))
    return counts,weights


def _movement_marginals(policy,obs,masks,batch_size):
    rows=[]
    with torch.no_grad():
        for start in range(0,len(obs),batch_size):
            dist=policy.get_distribution(obs[start:start+batch_size],action_masks=masks[start:start+batch_size])
            rows.append(torch.cat([head.probs for head in dist.distributions[:2]],dim=1).detach().clone())
    return torch.cat(rows,dim=0)


def _movement_divergence(reference,current):
    """Return per-observation KL(source||candidate) and JS for each marginal."""
    if reference.shape!=current.shape or reference.ndim!=2 or reference.shape[1]!=12:
        raise ValueError('Movement marginals require matching [N,9+3] probabilities')
    def kl(p,q):return (p*(p.clamp_min(1e-12).log()-q.clamp_min(1e-12).log())).sum(dim=1)
    out={}
    for name,begin,end in (('direction',0,9),('sprint',9,12)):
        p,q=reference[:,begin:end],current[:,begin:end];mid=(p+q)*.5
        out[name+'_kl']=kl(p,q).clamp_min(0.)
        out[name+'_js']=((kl(p,mid)+kl(q,mid))*.5).clamp_min(0.)
    return out


def _movement_report(reference,current):
    values=_movement_divergence(reference,current)
    report={name:{'mean':float(value.mean()),'max':float(value.max()),
                  'p95':float(torch.quantile(value,.95))} for name,value in values.items()}
    report['mean_movement_JS_nats']=float((values['direction_js']+values['sprint_js']).mean()*.5)
    report['interpretation']='fixed_observation_marginal_drift_only_not_preserved_game_ability'
    return report


def _legacy_three_log_probabilities(dist, support):
    """Normalize ONLY None/Roll/Light logits; Heavy/new logits have no effect.

    Each of 27 direction/sprint pairs has the immutable common feasible support
    measured when targets were built. Using raw logits avoids underflow when a
    Heavy/new action has very large probability in the full distribution.
    """
    if (support.ndim != 3 or support.shape != (dist._tactic_logits.shape[0],27,3)
            or support.dtype != torch.bool or not support.any(dim=-1).all()):
        raise ValueError('Legacy anchors require nonempty common None/Roll/Light support per movement pair')
    logits=dist._tactic_logits[:,:3].unsqueeze(1).expand(-1,27,-1)
    logp=torch.log_softmax(logits.masked_fill(~support,-torch.inf),dim=-1)
    return torch.where(support,logp,torch.zeros_like(logp))


def _legacy_anchor_targets(reference_policy,candidate_policy,obs,masks,batch_size):
    """Freeze v176 targets once, on real anchors and shared conditional masks."""
    rows={name:[] for name in ('movement','pair_weight','support','log_probability','probability')}
    with torch.no_grad():
        for start in range(0,len(obs),batch_size):
            o,m=obs[start:start+batch_size],masks[start:start+batch_size]
            old_masks=m[:,:16].clone();old_masks[:,15]=False
            teacher=reference_policy.get_distribution(o[:,:8433],action_masks=old_masks)
            student=candidate_policy.get_distribution(o,action_masks=m)
            support=m[:,12:15].bool().unsqueeze(1).expand(-1,27,-1).clone()
            for d in range(9):
                for s in range(3):
                    directions=torch.full((len(o),),d,dtype=torch.long,device=o.device)
                    sprints=torch.full((len(o),),s,dtype=torch.long,device=o.device)
                    support[:,d*3+s,2] &= ~(teacher._blocked_for(directions,sprints)
                                             | student._blocked_for(directions,sprints))
            logp=_legacy_three_log_probabilities(teacher,support)
            pd,ps=(head.probs for head in teacher.distributions[:2])
            values={'movement':torch.cat((pd,ps),dim=1),
                    'pair_weight':(pd[:,:,None]*ps[:,None,:]).reshape(-1,27),
                    'support':support,'log_probability':logp,'probability':logp.exp()*support}
            for key,value in values.items():rows[key].append(value.detach().clone())
    return {key:torch.cat(value,dim=0) for key,value in rows.items()}


def _legacy_anchor_divergence(reference,dist):
    candidate_movement=torch.cat([head.probs for head in dist.distributions[:2]],dim=1)
    values=_movement_divergence(reference['movement'],candidate_movement)
    logq=_legacy_three_log_probabilities(dist,reference['support'])
    p,logp=reference['probability'],reference['log_probability']
    q=logq.exp()*reference['support']
    per_pair=(p*(logp-logq)).sum(-1).clamp_min(0.)
    midpoint=(p+q)*.5
    logmid=midpoint.clamp_min(1e-12).log()
    js=((p*(logp-logmid)).sum(-1)+(q*(logq-logmid)).sum(-1))*.5
    values['legacy_tactic_kl']=(per_pair*reference['pair_weight']).sum(-1)
    values['legacy_tactic_js']=(js.clamp_min(0.)*reference['pair_weight']).sum(-1)
    values['legacy_tactic_reference']=(p*reference['pair_weight'][:,:,None]).sum(1)
    values['legacy_tactic_candidate']=(q*reference['pair_weight'][:,:,None]).sum(1)
    return values


def _legacy_anchor_report(policy,obs,masks,reference,batch_size):
    rows={}
    with torch.no_grad():
        for start in range(0,len(obs),batch_size):
            stop=start+batch_size
            dist=policy.get_distribution(obs[start:stop],action_masks=masks[start:stop])
            values=_legacy_anchor_divergence({k:v[start:stop] for k,v in reference.items()},dist)
            for key,value in values.items():rows.setdefault(key,[]).append(value.detach().clone())
    rows={key:torch.cat(value) for key,value in rows.items()}
    report={key:{'mean':float(value.mean()),'max':float(value.max()),'p95':float(torch.quantile(value,.95))}
            for key,value in rows.items() if value.ndim==1}
    for key in ('legacy_tactic_reference','legacy_tactic_candidate'):
        report[key]={name:float(rows[key][:,i].mean()) for i,name in enumerate(('none','roll','light'))}
    report['mean_objective_KL']=float((rows['direction_kl']+rows['sprint_kl']+rows['legacy_tactic_kl']).mean()/3)
    report['interpretation']='fixed_real_anchor_distribution_only_not_game_improvement'
    return report


def _conditional_tactic_log_prob(dist, actions):
    # Use the native logit distributions exactly as joint PPO log_prob does.
    # Categorical(probs=...) would clamp rare probabilities at dtype epsilon.
    return torch.where(dist._blocked_for(actions[:, 0], actions[:, 1]),
                       dist.blocked_tactic.log_prob(actions[:, 2]),
                       dist.distributions[2].log_prob(actions[:, 2]))


def _tactic_anchor_distribution(dist):
    """Actual conditional gates, weighted by the immutable source movement."""
    rows, movement = [], []
    reference = dist.distributions[0].probs
    for direction in range(9):
        for sprint in range(3):
            d = torch.full((len(reference),), direction, device=reference.device)
            s = torch.full_like(d, sprint)
            rows.append(dist._tactic_for(d, s).probs)
            movement.append(reference[:, direction] * dist.distributions[1].probs[:, sprint])
    return torch.stack(rows, 1), torch.stack(movement, 1)


def _tactic_anchor_KL(reference, movement, dist):
    candidate, _ = _tactic_anchor_distribution(dist)
    return ((reference * (reference.clamp_min(1e-30).log() - candidate.clamp_min(1e-30).log())).sum(-1) * movement).sum(-1).clamp_min(0)


def _measure(policy, obs, actions, masks, batch_size, weights=None, *, tactic_only=False, train_sprint=False,
             movement_only=None):
    total_loss, weighted_loss, joint_correct, tactic_correct = 0., 0., 0, 0
    sprint_loss, weighted_sprint_loss, sprint_correct = 0., 0., 0
    mixed_loss, weighted_mixed_loss = 0., 0.
    with torch.no_grad():
        for start in range(0, len(obs), batch_size):
            stop = start + batch_size
            dist = policy.get_distribution(obs[start:stop], action_masks=masks[start:stop])
            target = actions[start:stop]
            forbidden = dist._blocked_for(target[:, 0], target[:, 1]) & torch.isin(
                target[:, 2], torch.tensor((2, 3, 4), device=target.device))
            if forbidden.any():
                raise ValueError("Demonstration violates the recorded joint sprint/direction attack gate")
            logp = _conditional_tactic_log_prob(dist, target) if tactic_only else dist.log_prob(target)
            if not torch.isfinite(logp).all():
                raise ValueError("Nonfinite demonstration joint log probability")
            predicted = dist.mode()
            total_loss += float(-logp.sum().item())
            weighted_loss += float(-(logp*(weights[start:stop] if weights is not None else 1.)).sum().item())
            if movement_only is not None:
                mixed = _supervised_log_prob(dist,target,movement_only[start:stop])
                mixed_loss += float(-mixed.sum())
                weighted_mixed_loss += float(-(mixed*(weights[start:stop] if weights is not None else 1.)).sum())
            joint_correct += int((predicted == target).all(dim=1).sum().item())
            tactic_choice = dist._tactic_for(target[:, 0], target[:, 1]).probs.argmax(-1) if tactic_only else predicted[:, 2]
            tactic_correct += int((tactic_choice == target[:, 2]).sum().item())
            if train_sprint:
                sprint_logp = dist.distributions[1].log_prob(target[:, 1])
                sprint_loss += float(-sprint_logp.sum())
                weighted_sprint_loss += float(-(sprint_logp*(weights[start:stop] if weights is not None else 1.)).sum())
                sprint_correct += int((dist.distributions[1].probs.argmax(-1) == target[:, 1]).sum())
    if tactic_only:
        result = {'mean_negative_conditional_tactic_log_probability': total_loss / len(obs),
                'mean_weighted_negative_conditional_tactic_log_probability': weighted_loss / len(obs),
                'conditional_tactic_training_accuracy': tactic_correct / len(obs),
                'movement_labels': 'gate_context_only_not_supervised',
                'interpretation': 'conditional_tactic_demonstration_fit_only_not_joint_fit_or_game_progress'}
        if train_sprint:
            result.update(mean_negative_sprint_log_probability=sprint_loss/len(obs),
                mean_weighted_negative_sprint_log_probability=weighted_sprint_loss/len(obs),
                sprint_training_accuracy=sprint_correct/len(obs),
                movement_labels='Sprint supervised; direction gate context only, never a supervision target',
                interpretation='Sprint and conditional tactic demonstration fit, not full joint fit or game skill')
        return result
    result = {"mean_negative_joint_log_probability": total_loss / len(obs),
            "mean_weighted_negative_joint_log_probability":weighted_loss/len(obs),
            "joint_training_accuracy": joint_correct / len(obs),
            "tactic_training_accuracy": tactic_correct / len(obs),
            "interpretation": "demonstration_fit_only_not_game_progress_or_PPO_learning"}
    if movement_only is not None:
        result.update(mean_negative_mixed_supervision_log_probability=mixed_loss/len(obs),
            mean_weighted_negative_mixed_supervision_log_probability=weighted_mixed_loss/len(obs),
            movement_only_rows=int(movement_only.sum()),
            joint_metrics='diagnostic only; selected path None has no tactic target in the fitted objective',
            interpretation='partial movement and retained joint demonstration fit only, not game progress')
    return result


def legacy_head_optin_contract(policy, optimizer):
    """Validate the two explicit parameter layouts without resetting Adam.

    V2 keeps direction9/sprint3/None/Roll/Light in the old 15-row tensor and
    HeavyTap plus the other new tactics in a separate younger 12-row tensor.
    Row count alone is insufficient: policy, module and optimizer must agree.
    """
    head = policy.action_net
    layout = getattr(head, 'head_layout', None)
    dimensions = {HEAD_LAYOUT_V1: (16,11), HEAD_LAYOUT_V2: (15,12)}
    if (type(head) is not AppendTacticHead or layout not in dimensions
            or getattr(policy, 'full_tactic_head_layout', None) != layout):
        raise RuntimeError('Opt-in legacy head requires matching explicit v1/v2 AppendTacticHead layout')
    old_rows, new_rows = dimensions[layout]
    if type(optimizer) is not torch.optim.Adam:
        raise RuntimeError('Opt-in legacy head requires the existing validated Adam optimizer')
    parameters = dict(policy.named_parameters())
    names = ('action_net.weight','action_net.bias','action_net.weight_extra','action_net.bias_extra')
    expected = ((old_rows,head.in_features),(old_rows,),(new_rows,head.in_features),(new_rows,))
    members = [parameter for group in optimizer.param_groups for parameter in group['params']]
    steps = {}
    if head.out_features != sum(ACTION_DIMS):
        raise RuntimeError('Opt-in legacy head output dimensions differ from full15 actions')
    for name, shape in zip(names, expected):
        parameter = getattr(head, name.split('.')[-1])
        if (parameters.get(name) is not parameter or tuple(parameter.shape) != shape
                or sum(member is parameter for member in members) != 1):
            raise RuntimeError('Opt-in legacy head dimensions/parameter identity/Adam membership mismatch')
        state = optimizer.state.get(parameter,{})
        if not state:
            steps[name] = 0.
            continue
        if set(state) not in ({'step','exp_avg','exp_avg_sq'}, {'step','exp_avg','exp_avg_sq','max_exp_avg_sq'}):
            raise RuntimeError('Opt-in legacy head has unsupported Adam state')
        step = state['step']
        if (not torch.is_tensor(step) or step.numel()!=1 or not torch.isfinite(step).all()
                or float(step)<0 or float(step)!=int(float(step))):
            raise RuntimeError('Opt-in legacy head has invalid Adam step')
        for key,value in state.items():
            if key!='step' and (not torch.is_tensor(value) or tuple(value.shape)!=shape
                               or not torch.isfinite(value).all()):
                raise RuntimeError('Opt-in legacy head has invalid Adam moment dimensions/values')
        steps[name] = float(step)
    return dict(head_layout=layout, legacy_rows=old_rows, extra_rows=new_rows,
        row_semantics=('direction9 + sprint3 + None/Roll/Light/HeavyTap' if layout==HEAD_LAYOUT_V1
                       else 'direction9 + sprint3 + None/Roll/Light; HeavyTap is in the independent 12-row extra head'),
        parameter_names=list(names), Adam_steps=steps,
        no_parameter_replacement_or_Adam_clock_merge=True)


def initialize(source_checkpoint, dataset, output, *, epochs=40, batch_size=128,
               learning_rate=.001, seed=740321, device="cuda", balance_tactics=False,
               anchor_dataset=None,anchor_coefficient=0.,policy_version=None,
               legacy_reference_checkpoint=None,train_legacy_action_head=False,train_tactic_only_residual=False,
               heldout_dataset=None,train_sprint_tactic_residuals=False,
               retreat_path_none_movement_only=False):
    """CPU is accepted for synthetic unit fixtures; the CLI requires CUDA."""
    if type(epochs) is not int or not 1 <= epochs <= 1024:
        raise ValueError("Demonstration fitting requires a bounded 1..1024 epochs")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Positive integer minibatch size required")
    if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Finite positive demonstration learning rate required")
    if (isinstance(anchor_coefficient,bool) or not math.isfinite(anchor_coefficient) or anchor_coefficient<0
            or (anchor_coefficient>0 and anchor_dataset is None)):
        raise ValueError('A positive finite anchor coefficient requires an explicit fixed anchor dataset')
    if legacy_reference_checkpoint is not None and anchor_dataset is None:
        raise ValueError('A legacy reference checkpoint requires explicit fixed real anchors')
    if type(train_legacy_action_head) is not bool:
        raise ValueError('train_legacy_action_head must be an explicit boolean')
    if (type(train_tactic_only_residual) is not bool or
            (train_tactic_only_residual and (train_legacy_action_head or legacy_reference_checkpoint is not None))):
        raise ValueError('Tactic-only scope is exclusive; it cannot train the old head or use a legacy teacher')
    if (type(train_sprint_tactic_residuals) is not bool or
            (train_sprint_tactic_residuals and (train_tactic_only_residual or train_legacy_action_head
                                               or legacy_reference_checkpoint is not None))):
        raise ValueError('Sprint+tactic residual scope is exclusive; no original head or legacy teacher')
    conditional_scope = train_tactic_only_residual or train_sprint_tactic_residuals
    if (type(retreat_path_none_movement_only) is not bool
            or (retreat_path_none_movement_only and conditional_scope)):
        raise ValueError('Retreat path movement supervision requires the joint BC parameter scope')
    source, destination = Path(source_checkpoint).resolve(), Path(output).resolve()
    if destination.exists() or source == destination or source in destination.parents:
        raise FileExistsError("Output must be a new directory outside the immutable source checkpoint")
    observations, labels, action_masks, provenance = read_dataset(dataset)
    selected_path_rows = path_supervision_report = None
    heldout_selected_path_rows = heldout_path_report = None
    if retreat_path_none_movement_only:
        selected_path_rows,path_supervision_report = retreat_path_supervision(
            observations,labels,action_masks,provenance)
    heldout_data = read_dataset(heldout_dataset) if heldout_dataset is not None else None
    if heldout_data is not None and retreat_path_none_movement_only:
        heldout_selected_path_rows,heldout_path_report = retreat_path_supervision(*heldout_data)
    source_files = files(source)
    # Named scenario RNG is restored and saved unchanged by offline BC. Shuffle
    # uses a separate generator and cannot change opponent scenario order.
    generators = {"scenario": np.random.default_rng(0)}
    model, metadata, extra = load_checkpoint(source, env=None, model_class=BoundaryMaskablePPO,
                                             device=device, generators=generators)
    source_version=model.boundary_policy_version
    if type(source_version) is not int or source_version<176 or metadata['manifest'].get('policy_version')!=source_version:
        raise ValueError('Source model and manifest must agree on a supported policy version')
    target_version=source_version+1 if policy_version is None else policy_version
    if type(target_version) is not int or target_version<=source_version:
        raise ValueError('Candidate policy version must be greater than its source version')
    if any(getattr(model,name,False) for name in ('_optimizer_tainted','_architecture_migration_failed')):
        raise ValueError('A tainted source optimizer or failed architecture migration cannot initialize demonstrations')
    original_full=tuple(model.action_space.nvec)==ACTION_DIMS
    if not original_full and source_version!=176:
        raise ValueError('Only original v176 may first migrate; later sources must already be full tactics')
    counters = {name: getattr(model, name) for name in ("num_timesteps", "_n_updates", "_episode_num")}
    before_parameters, before_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    original_scope = deepcopy(getattr(model, "frozen_policy_parameter_names", ()))
    original_requires_grad = {name: parameter.requires_grad for name, parameter in model.policy.named_parameters()}
    normalization = {**deepcopy(metadata["normalization"]["config"]),
                     "schema": provenance["manifest"]["schema"], "action_dimensions": list(ACTION_DIMS)}
    migration = prepare_full_tactics_checkpoint(model, metadata["normalization"]["config"], normalization,
                                               migrate=not original_full, source_manifest=metadata['manifest'])
    fitting_baseline_parameters, fitting_baseline_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    migration_reset_legacy_slot3 = bool(migration and migration.get('legacy_slot3_reinitialized_as_new_Heavy'))
    policy, optimizer = model.policy, model.policy.optimizer
    parameters = dict(policy.named_parameters())
    # An explicit architecture migration may add parameters. Preserve the
    # source flags for existing names and the migration defaults for new ones.
    restored_requires_grad = {name: original_requires_grad.get(name, parameter.requires_grad)
                              for name, parameter in parameters.items()}
    trained_names = [name for name in parameters if (
        name.startswith("mlp_extractor.full_tactic_policy.")
        or name in ("action_net.weight_extra", "action_net.bias_extra"))]
    if conditional_scope:
        if getattr(policy, 'tactic_only_residual_version', None) is None:
            raise ValueError('Tactic-only BC requires a previously explicit zero-residual migration checkpoint')
        trained_names = [name for name in parameters if name.startswith('tactic_only_residual.')]
        if train_sprint_tactic_residuals:
            if getattr(policy,'sprint_only_residual_version',None) is None:
                raise ValueError('Sprint+tactic BC requires the explicit separate zero Sprint migration checkpoint')
            trained_names.extend(name for name in parameters if name.startswith('sprint_only_residual.'))
    if not trained_names:
        raise RuntimeError("No full actor residual/extra-head parameters available for demonstration fitting")
    legacy_head_names=('action_net.weight','action_net.bias')
    legacy_head_contract = None
    if train_legacy_action_head:
        legacy_head_contract = legacy_head_optin_contract(policy, optimizer)
        trained_names.extend(legacy_head_names)
    if any(not restored_requires_grad[name] for name in trained_names):
        raise ValueError('Demonstration training parameters overlap the saved frozen training scope')
    protected_names=set(before_parameters)-set(trained_names)
    trained_source_Adam_steps={name:float(optimizer.state.get(parameters[name],{}).get('step',0))
                              for name in trained_names}
    saved_lrs = [group["lr"] for group in optimizer.param_groups]
    obs = torch.as_tensor(observations, device=model.device)
    actions = torch.as_tensor(labels, device=model.device)
    masks = torch.as_tensor(action_masks, device=model.device)
    movement_only = (torch.as_tensor(selected_path_rows,device=model.device)
                     if selected_path_rows is not None else None)
    heldout_movement_only = (torch.as_tensor(heldout_selected_path_rows,device=model.device)
                             if heldout_selected_path_rows is not None else None)
    label_counts,label_weights=tactic_weights(labels,balance_tactics)
    weights = torch.as_tensor(label_weights, dtype=obs.dtype, device=model.device)
    policy.set_training_mode(False)
    initial_fit = _measure(policy, obs, actions, masks, batch_size,weights,tactic_only=conditional_scope,
        train_sprint=train_sprint_tactic_residuals,movement_only=movement_only)
    heldout_provenance = heldout_tensors = heldout_initial_fit = heldout_final_fit = None
    if heldout_data is not None:
        ho,ha,hm,heldout_provenance = heldout_data
        if heldout_provenance['manifest']['schema'] != normalization['schema']:
            raise ValueError('Heldout observations must use the identical saved schema')
        if heldout_provenance['sha256'] == provenance['sha256']:
            raise ValueError('Heldout archive must differ from the training archive')
        heldout_tensors = tuple(torch.as_tensor(value,device=model.device) for value in (ho,ha,hm))
        heldout_initial_fit = _measure(policy,*heldout_tensors,batch_size,tactic_only=conditional_scope,
            train_sprint=train_sprint_tactic_residuals,movement_only=heldout_movement_only)
    initial_demo_movement=_movement_marginals(policy,obs,masks,batch_size)
    sampling_rng_before=rng_fingerprint(capture_rng_state(generators))
    anchor_provenance=None;anchor_obs=anchor_masks=anchor_reference=None
    tactic_anchor_reference = tactic_anchor_movement = None
    legacy_teacher=legacy_targets=legacy_provenance=legacy_initial_fit=legacy_final_fit=None
    if anchor_dataset is not None:
        anchor_values,anchor_mask_values,anchor_provenance=read_anchors(anchor_dataset,normalization['schema'])
        anchor_obs=torch.as_tensor(anchor_values,device=model.device)
        anchor_masks=torch.as_tensor(anchor_mask_values,device=model.device)
        if legacy_reference_checkpoint is None:
            anchor_reference=_movement_marginals(policy,anchor_obs,anchor_masks,batch_size)
            if conditional_scope:
                target_rows, movement_rows = [], []
                with torch.no_grad():
                    for start in range(0, len(anchor_obs), batch_size):
                        dist = policy.get_distribution(anchor_obs[start:start+batch_size], action_masks=anchor_masks[start:start+batch_size])
                        target, move = _tactic_anchor_distribution(dist)
                        target_rows.append(target.detach().clone()); movement_rows.append(move.detach().clone())
                tactic_anchor_reference, tactic_anchor_movement = torch.cat(target_rows), torch.cat(movement_rows)
        else:
            teacher_path=Path(legacy_reference_checkpoint).resolve()
            teacher_files=files(teacher_path)
            # Loading an independent policy can consume construction RNG even
            # without RNG restore. Preserve the student's actual sampling RNG.
            rng_before_teacher=capture_rng_state(generators)
            try:
                legacy_teacher,teacher_metadata,_=load_checkpoint(teacher_path,env=None,
                    model_class=BoundaryMaskablePPO,device=device,restore_rng=False)
                if (getattr(legacy_teacher,'boundary_policy_version',None)!=176
                        or teacher_metadata['manifest'].get('policy_version')!=176
                        or tuple(legacy_teacher.action_space.nvec)!=(9,3,4)
                        or legacy_teacher.observation_space.shape!=(8433,)
                        or teacher_metadata['normalization'].get('kind')!='fixed'
                        or teacher_metadata['normalization']['config']['schema']!=normalization['schema']['prefix_schema']):
                    raise ValueError('Legacy teacher must be frozen v176 with the exact 8433 prefix and four-slot transport')
                legacy_teacher.policy.set_training_mode(False)
                for parameter in legacy_teacher.policy.parameters():parameter.requires_grad_(False)
                teacher_parameters=parameter_hashes(legacy_teacher)
                teacher_optimizer=optimizer_state_hashes(legacy_teacher)
                teacher_counters={name:getattr(legacy_teacher,name) for name in counters}
                legacy_targets=_legacy_anchor_targets(legacy_teacher.policy,policy,anchor_obs,anchor_masks,batch_size)
            finally:
                restore_rng_state(rng_before_teacher,generators)
            anchor_reference=legacy_targets['movement']
            legacy_provenance={'checkpoint':str(teacher_path),'files_sha256':teacher_files,
                'policy_version':176,'native_PPO_counters':teacher_counters,
                'reference_target_sha256':{k:hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()
                                           for k,v in legacy_targets.items()},
                'target_actions':['none','roll','light'],'excluded_untrained_Heavy':True,
                'new_tactic_total_mass_targeted':False,'target_generation_no_grad_once':True,
                'source_sampling_RNG_preserved_during_teacher_load':True,
                'support':'saved actual masks intersected with both direction/sprint conditional gates',
                'conditional_weight':'frozen teacher direction*sprint probabilities'}
            legacy_initial_fit=_legacy_anchor_report(policy,anchor_obs,anchor_masks,legacy_targets,batch_size)
    with torch.no_grad():
        initial_values = policy.predict_values(obs).clone()
    shuffle = torch.Generator(device=model.device)
    shuffle.manual_seed(seed)
    anchor_shuffle=torch.Generator(device=model.device)
    anchor_shuffle.manual_seed(seed+1)
    history, updates = [], 0
    started = time.perf_counter()
    try:
        # All temporary trainability/LR changes are covered by finally. Source
        # and heldout/anchor validation above must not leave a partial BC scope.
        for name, parameter in parameters.items():
            parameter.requires_grad_(name in trained_names)
            parameter.grad = None
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        for epoch in range(epochs):
            order = torch.randperm(len(obs), generator=shuffle, device=model.device)
            total_loss,total_joint,total_anchor,total_movement,total_legacy = 0.,0.,0.,0.,0.
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                # Original joint action and actual recorded masks; there is no
                # action rewriting, PPO ratio, reward, GAE or on-policy claim.
                dist = policy.get_distribution(obs[indices], action_masks=masks[indices])
                fit_logp = (_conditional_tactic_log_prob(dist, actions[indices]) if conditional_scope
                            else _supervised_log_prob(dist, actions[indices],
                                movement_only[indices] if movement_only is not None else None))
                if train_sprint_tactic_residuals:
                    fit_logp = fit_logp + dist.distributions[1].log_prob(actions[indices,1])
                joint_loss = -(fit_logp*weights[indices]).mean()
                anchor_loss=torch.zeros((),dtype=obs.dtype,device=model.device)
                movement_loss=legacy_loss=anchor_loss
                if anchor_reference is not None and anchor_coefficient>0:
                    selected=torch.randperm(len(anchor_obs),generator=anchor_shuffle,device=model.device)[:batch_size]
                    anchor_dist=policy.get_distribution(anchor_obs[selected],action_masks=anchor_masks[selected])
                    if conditional_scope:
                        anchor_loss = _tactic_anchor_KL(tactic_anchor_reference[selected],
                                                       tactic_anchor_movement[selected], anchor_dist).mean()
                        legacy_loss = anchor_loss
                        if train_sprint_tactic_residuals:
                            candidate=torch.cat([head.probs for head in anchor_dist.distributions[:2]],dim=1)
                            movement_loss=_movement_divergence(anchor_reference[selected],candidate)['sprint_kl'].mean()
                            anchor_loss=anchor_loss+movement_loss
                    elif legacy_targets is None:
                        candidate=torch.cat([head.probs for head in anchor_dist.distributions[:2]],dim=1)
                        divergence=_movement_divergence(anchor_reference[selected],candidate)
                        anchor_loss=(divergence['direction_kl']+divergence['sprint_kl']).mean()*.5
                        movement_loss=anchor_loss
                    else:
                        divergence=_legacy_anchor_divergence({k:v[selected] for k,v in legacy_targets.items()},anchor_dist)
                        movement_loss=(divergence['direction_kl']+divergence['sprint_kl']).mean()*.5
                        legacy_loss=divergence['legacy_tactic_kl'].mean()
                        anchor_loss=(movement_loss*2+legacy_loss)/3
                loss=joint_loss+anchor_coefficient*anchor_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite demonstration loss")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_([parameters[n] for n in trained_names], 1.)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("Nonfinite demonstration gradient")
                optimizer.step()
                total_loss += float(loss.item()) * len(indices)
                total_joint+=float(joint_loss.item())*len(indices)
                total_anchor+=float(anchor_loss.item())*len(indices)
                total_movement+=float(movement_loss.item())*len(indices)
                total_legacy+=float(legacy_loss.item())*len(indices)
                updates += 1
            history.append({'epoch':epoch+1,'mean_total_objective':total_loss/len(obs),
                ('mean_weighted_sprint_plus_conditional_tactic_NLL' if train_sprint_tactic_residuals else
                 'mean_weighted_conditional_tactic_NLL' if conditional_scope else
                 'mean_weighted_mixed_supervision_NLL' if retreat_path_none_movement_only else 'mean_weighted_joint_NLL'):total_joint/len(obs),
                ('mean_anchor_sprint_KL' if train_sprint_tactic_residuals else 'mean_anchor_movement_KL'):total_movement/len(obs),
                ('mean_anchor_source_tactic_KL' if conditional_scope else 'mean_anchor_legacy_tactic_KL'):total_legacy/len(obs),'mean_anchor_objective_KL':total_anchor/len(obs)})
        final_fit = _measure(policy, obs, actions, masks, batch_size,weights,tactic_only=conditional_scope,
            train_sprint=train_sprint_tactic_residuals,movement_only=movement_only)
        if heldout_tensors is not None:
            heldout_final_fit = _measure(policy,*heldout_tensors,batch_size,tactic_only=conditional_scope,
                train_sprint=train_sprint_tactic_residuals,movement_only=heldout_movement_only)
        demo_movement_drift=_movement_report(initial_demo_movement,_movement_marginals(policy,obs,masks,batch_size))
        anchor_movement_drift=(_movement_report(anchor_reference,_movement_marginals(policy,anchor_obs,anchor_masks,batch_size))
                               if anchor_reference is not None else None)
        if legacy_targets is not None:
            legacy_final_fit=_legacy_anchor_report(policy,anchor_obs,anchor_masks,legacy_targets,batch_size)
        if conditional_scope:
            protected_columns=9 if train_sprint_tactic_residuals else 12
            torch.testing.assert_close(initial_demo_movement[:,:protected_columns],
                _movement_marginals(policy,obs,masks,batch_size)[:,:protected_columns],rtol=0,atol=0)
            if anchor_reference is not None:
                torch.testing.assert_close(anchor_reference[:,:protected_columns],
                    _movement_marginals(policy,anchor_obs,anchor_masks,batch_size)[:,:protected_columns],rtol=0,atol=0)
    finally:
        optimizer.zero_grad(set_to_none=True)
        for group, lr in zip(optimizer.param_groups, saved_lrs):
            group["lr"] = lr
        # Remove only BC's temporary scope; the source PPO scope remains a
        # persistent checkpoint contract on success and on fitting failures.
        for name, parameter in parameters.items():
            parameter.requires_grad_(restored_requires_grad[name])
        model.frozen_policy_parameter_names = deepcopy(original_scope)
    saved_training_scope = apply_saved_training_scope(model)
    if {name: parameter.requires_grad for name, parameter in parameters.items()} != restored_requires_grad:
        raise RuntimeError('Saved source training scope disagrees with restored requires_grad flags')
    after_parameters, after_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    final_legacy_head_contract = None
    if train_legacy_action_head:
        final_legacy_head_contract = legacy_head_optin_contract(policy, optimizer)
        for name, step in legacy_head_contract['Adam_steps'].items():
            if final_legacy_head_contract['Adam_steps'][name] != step + updates:
                raise RuntimeError('Opt-in head Adam clock did not advance once per demonstration update')
    if any(after_parameters[name] != fitting_baseline_parameters[name] for name in protected_names):
        raise RuntimeError("A protected legacy/critic tensor or buffer changed during demonstration fitting")
    if any(after_optimizer["state"].get(name) != state for name,state in fitting_baseline_optimizer['state'].items() if name not in trained_names):
        raise RuntimeError("Protected legacy/critic Adam moments changed during demonstration fitting")
    if counters != {name: getattr(model, name) for name in counters}:
        raise RuntimeError("PPO timestep/update/episode counters changed during supervised initialization")
    if rng_fingerprint(capture_rng_state(generators))!=sampling_rng_before:
        raise RuntimeError('Sampling/scenario RNG changed during deterministic offline demonstration fitting')
    with torch.no_grad():
        torch.testing.assert_close(policy.predict_values(obs), initial_values, rtol=0, atol=0)
    if files(source) != source_files:
        raise RuntimeError("Source checkpoint files changed")
    if legacy_teacher is not None:
        if (files(teacher_path)!=teacher_files or parameter_hashes(legacy_teacher)!=teacher_parameters
                or optimizer_state_hashes(legacy_teacher)!=teacher_optimizer
                or teacher_counters!={name:getattr(legacy_teacher,name) for name in counters}):
            raise RuntimeError('Frozen legacy teacher files, parameters, optimizer or counters changed')
        if any(legacy_targets[k].requires_grad or hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()!=
               legacy_provenance['reference_target_sha256'][k] for k,v in legacy_targets.items()):
            raise RuntimeError('Immutable legacy reference targets changed')
        legacy_provenance['teacher_and_targets_unchanged']=True
    model.boundary_policy_version = target_version
    model.last_stop_reason = None
    model._last_obs = model._last_original_obs = None
    model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
    model.rollout_buffer.reset()
    model._batch_ready=False
    report = {"schema": ("full_tactic_demonstration_initialization_v5" if train_legacy_action_head else
                         "full_tactic_demonstration_initialization_v3" if legacy_targets is not None else "full_tactic_demonstration_initialization_v2"),
        "method": "supervised_behavioral_cloning_of_actual_masked_joint_actions_not_PPO",
        "source_policy_version": source_version, "policy_version": target_version, "source_checkpoint": str(source),
        "source_files_sha256": source_files, "dataset": provenance, "migration": migration,
        "training_parameters": trained_names, "epochs": epochs, "batch_size": batch_size,
        'architecture_transition':'existing_full_policy_no_migration' if original_full else 'explicit_legacy_to_full_migration',
        'protected_source_parameter_names':sorted(protected_names),
        'source_parameter_names_changed':[name for name,value in before_parameters.items() if after_parameters[name]!=value],
        'source_Adam_state_names_changed':[name for name,state in before_optimizer['state'].items()
                                           if after_optimizer['state'].get(name)!=state],
        'existing_full_actor_Adam_continued':original_full,'source_rollout_not_reused_after_policy_change':True,
        "old_actor_weights_preserved_but_actor_outputs_may_change_via_new_residual": not train_legacy_action_head and not migration_reset_legacy_slot3,
        'source_migration_slot3_reset_before_BC':migration_reset_legacy_slot3,
        'train_legacy_action_head':train_legacy_action_head,
        'legacy_action_head_scope':{'enabled':train_legacy_action_head,
            'authorized_parameter_names':list(legacy_head_names) if train_legacy_action_head else [],
            'existing_Adam_moments_continued_and_allowed_to_change':train_legacy_action_head,
            'rows':legacy_head_contract['row_semantics'] if legacy_head_contract else 'not opted in; existing head remains protected',
            'head_layout':getattr(policy.action_net,'head_layout',None),
            'layout_and_Adam_before':legacy_head_contract,
            'layout_and_Adam_after':final_legacy_head_contract,
            'all_four_head_Adam_clocks_advanced_exactly_by_updates':True if train_legacy_action_head else None,
            'direction_sprint_tactic_labels_jointly_supervised':train_legacy_action_head,
            'source_parameter_names_changed':[name for name in legacy_head_names
                if after_parameters[name]!=before_parameters[name]],
            'shared_embedding_and_legacy_actor_critic_encoders_frozen':True},
        "learning_rate": learning_rate, "gradient_clip_norm": 1., "shuffle_seed": seed,
        "demonstration_optimizer_updates": updates, "demonstration_presentations": epochs * len(obs),
        "balance_tactics": balance_tactics, "tactic_label_counts": label_counts.tolist(),
        "row_loss_weights": label_weights.tolist(),
        "training_loss_semantics": "inverse_frequency_tactic_weighted_joint_NLL" if balance_tactics else "joint_NLL",
        "native_PPO_counters_unchanged": counters, "real_game_samples_added": 0,
        "initial_fit": initial_fit, "final_fit": final_fit, "loss_history": history,
        'heldout_demonstrations':{'dataset':heldout_provenance,'initial_fit':heldout_initial_fit,
            'final_fit':heldout_final_fit,'used_in_optimizer':False,
            'interpretation':'caller_split_independent_chains; demonstration transfer only, not a frozen game evaluation'},
        'demonstration_observation_movement_drift':demo_movement_drift,
        'movement_anchor':{'dataset':anchor_provenance,'coefficient':anchor_coefficient,
            'objective':('coefficient * mean((KL(teacher_direction||candidate_direction)+KL(teacher_sprint||candidate_sprint)+E_teacher_movement[KL(teacher_old3||candidate_old3)])/3)'
                         if legacy_targets is not None else 'coefficient * mean((KL(source_direction||candidate_direction)+KL(source_sprint||candidate_sprint))/2)'),
            'reference':('frozen v176 legacy reference' if legacy_targets is not None else 'immutable source checkpoint marginals at the exact fixed anchor observations and masks'),
            'reference_probabilities_sha256':hashlib.sha256(anchor_reference.cpu().numpy().tobytes()).hexdigest() if anchor_reference is not None else None,
            'final_drift':anchor_movement_drift,'anchor_shuffle_seed':seed+1,
            'not_a_hard_behavior_constraint':True,'frozen_game_distance_evaluation_still_required':True},
        'legacy_choice_anchor':{'enabled':legacy_targets is not None,'reference':legacy_provenance,
            'initial_fit':legacy_initial_fit,'final_fit':legacy_final_fit},
        "seconds": time.perf_counter() - started, "device": str(model.device),
        "old_parameters_Adam_and_critic_values_preserved": not train_legacy_action_head and not migration_reset_legacy_slot3,
        'protected_parameters_Adam_and_critic_values_preserved':True,
        'critic_values_exact':True,
        'sampling_and_scenario_RNG_unchanged':True,'sampling_RNG_sha256':sampling_rng_before,
        'preservation_scope':('all source parameters and Adam except listed full actor residual/extra-head training parameters'
            + (' and explicitly opted-in original action_net.weight/bias' if train_legacy_action_head else '')
            + ('; explicit pre-BC migration row15 semantic reset recorded separately' if migration_reset_legacy_slot3 else '')
            + '; shared embedding/legacy actor and critic encoders frozen; critic output exact'),
        "old_frozen_parameter_scope_removed": [],
        "source_frozen_parameter_scope_preserved": list(original_scope),
        "source_requires_grad_restored": restored_requires_grad,
        "saved_policy_training_scope": saved_training_scope,
        "temporary_demonstration_freeze_removed_before_save": True,
        "PPO_optimizer_learning_rates_restored": saved_lrs,
        "runtime_forced_combo_installed": False, "restart_requires_new_episode": True,
        "immediate_frozen_game_evaluation_required": True,
        "claim_boundary": "Training accuracy means demonstration fitting only; no game improvement is claimed."}
    if retreat_path_none_movement_only:
        report.update(schema='full_tactic_demonstration_initialization_path_movement_v1',
            method='supervised_verified_path_movement_and_retained_joint_BC_not_PPO',
            training_loss_semantics='weighted Direction_NLL+Sprint_NLL on verified retreat path None; weighted joint_NLL elsewhere',
            retreat_path_none_supervision={'enabled':True,'training':path_supervision_report,
                'heldout':heldout_path_report,'row_weights_and_anchor_objective_unchanged':True,
                'no_direct_tactic_logit_gradient_from_selected_path_rows':True,
                'shared_trainable_parameters_can_indirectly_change_tactic_probabilities':True,
                'original_labels_and_runtime_probability_semantics_unchanged':True})
        report['legacy_action_head_scope']['direction_sprint_tactic_labels_jointly_supervised'] = False
        report['legacy_action_head_scope']['supervision'] = 'selected path None: direction/Sprint only; all other labels: joint'
    if conditional_scope:
        anchor_final_KL = None
        if tactic_anchor_reference is not None:
            with torch.no_grad():
                values = [_tactic_anchor_KL(tactic_anchor_reference[start:start+batch_size],
                    tactic_anchor_movement[start:start+batch_size], policy.get_distribution(
                    anchor_obs[start:start+batch_size],action_masks=anchor_masks[start:start+batch_size]))
                    for start in range(0,len(anchor_obs),batch_size)]
            anchor_final_KL = float(torch.cat(values).mean())
        report.update(schema='full_tactic_demonstration_initialization_tactic_only_v1',
            method='supervised_conditional_tactic_behavioral_cloning_not_PPO',
            train_tactic_only_residual=True, movement_labels='recorded_direction_sprint_used_only_as_conditional_gate_context',
            training_loss_semantics='weighted_conditional_tactic_NLL',
            direction_sprint_logits_and_probabilities_exact=True,
            existing_full_actor_Adam_continued=False, old_parameters_Adam_and_critic_values_preserved=True,
            old_actor_weights_preserved_but_actor_outputs_may_change_via_new_residual=False,
            preservation_scope='all preexisting heads/shared encoders/critic parameters and Adam fixed; only tactic_only_residual changes',
            tactic_anchor={'enabled':tactic_anchor_reference is not None,'coefficient':anchor_coefficient,
                'objective':'E_source_direction_sprint KL(source_conditional_tactic || candidate_conditional_tactic)',
                'source_targets_frozen_before_BC':True,'final_mean_KL':anchor_final_KL,
                'schema_match':'exact_full_schema_and_27_mask_layout_required',
                'context':'same current conditional gate implementation for source and candidate with saved historical masks; not live-legal-mask recertification'})
        report['movement_anchor']['objective']='movement is exactly fixed; source conditional tactic KL supplies bounded rehearsal'
        if train_sprint_tactic_residuals:
            report.update(schema='full_tactic_demonstration_initialization_sprint_tactic_v1',
                method='supervised_Sprint_plus_conditional_tactic_BC_not_PPO',
                train_tactic_only_residual=False,train_sprint_tactic_residuals=True,
                movement_labels='Sprint supervised; direction only gives actual conditional gate context',
                training_loss_semantics='weighted(Sprint_NLL+conditional_tactic_NLL)',
                direction_sprint_logits_and_probabilities_exact=False,
                direction_logits_and_probabilities_exact=True,
                preservation_scope='all original heads/shared encoders/critic and their Adam fixed; only existing tactic residual and separate new Sprint residual change')
            report['tactic_anchor']['objective']='KL(source_Sprint||candidate_Sprint) + E_source_direction_sprint KL(source_conditional_tactic||candidate_conditional_tactic)'
            report['movement_anchor']['objective']=report['tactic_anchor']['objective']
            report['tactic_anchor']['separate_Sprint_branch_Adam_not_appended_to_aged_tactic_tensor']=True
            report['tactic_anchor']['final_mean_Sprint_KL']=(anchor_movement_drift['sprint_kl']['mean']
                                                            if anchor_movement_drift is not None else None)
            report['residual_Adam_scope']={
                'existing_tactic_residual':'source moments and step continued; allowed to change',
                'separate_Sprint_residual':'independent parameter tensors and per-parameter Adam clocks',
                'all_other_source_Adam':'unchanged',
                'source_steps':trained_source_Adam_steps,
                'final_steps':{name:float(optimizer.state[parameters[name]]['step'])
                    for name in trained_names if parameters[name] in optimizer.state}}
    model.full_tactic_demonstration_initialization = deepcopy(report)
    manifest = deepcopy(metadata["manifest"])
    source_code = manifest.get("code_sha256")
    source_snapshot = manifest.pop("source_snapshot", None)
    inherited_migration=deepcopy(manifest.get('full_tactic_migration'))
    manifest.update(policy_id="full-tactic-demo:" + uuid.uuid4().hex, policy_version=target_version,
        status="demonstration_initialized_candidate_not_game_certified",
        policy_class=f"{type(policy).__module__}.{type(policy).__name__}", policy_variant=model.policy_variant,
        fixed_normalization=normalization, full_tactic_migration=migration if migration is not None else inherited_migration,
        full_tactic_demonstration_initialization=report,
        training_performed=True, training_kind="supervised_demonstration_initialization_not_PPO",
        native_PPO_updates_added=0, real_game_samples_added=0,
        policy_training_scope=deepcopy(saved_training_scope),
        code_sha256=source_manifest(ROOT), source_checkpoint_code_sha256=source_code,
        source_checkpoint_source_snapshot=source_snapshot,
        best_verified_usage_version=None, restart_requires_new_episode=True,
        initialization_script={"path": str(Path(__file__).resolve()), "sha256": sha(__file__)})
    extra = {"source_extra_state": extra, "restart_requires_new_episode": True,
             "demonstration_shuffle_state": shuffle.get_state().cpu(),
             'anchor_shuffle_state':anchor_shuffle.get_state().cpu(),"policy_version": target_version}
    staging = destination.with_name("." + destination.name + ".unverified-" + uuid.uuid4().hex)
    save_checkpoint(model, staging, manifest=manifest, fixed_normalization=normalization,
                    generators=generators, extra_state=extra)
    restored, saved_metadata, _ = load_checkpoint(staging, env=None, model_class=BoundaryMaskablePPO,
                                                  device=device, generators=generators)
    if parameter_hashes(restored) != after_parameters or optimizer_state_hashes(restored) != after_optimizer:
        raise RuntimeError("Demonstration candidate parameter/Adam roundtrip mismatch")
    if restored.boundary_policy_version != target_version or counters != {name: getattr(restored, name) for name in counters}:
        raise RuntimeError("Demonstration candidate version/counter roundtrip mismatch")
    if ({name: parameter.requires_grad for name, parameter in restored.policy.named_parameters()} != restored_requires_grad
            or tuple(getattr(restored, 'frozen_policy_parameter_names', ())) != tuple(original_scope)
            or apply_saved_training_scope(restored) != saved_training_scope
            or saved_metadata['manifest'].get('policy_training_scope') != saved_training_scope):
        raise RuntimeError("Source training scope/requires_grad did not survive checkpoint reconstruction")
    if rng_fingerprint(capture_rng_state(generators))!=sampling_rng_before:
        raise RuntimeError('Sampling/scenario RNG roundtrip mismatch')
    if retreat_path_none_movement_only:
        expected = report['retreat_path_none_supervision']
        if (saved_metadata['manifest']['full_tactic_demonstration_initialization'].get('retreat_path_none_supervision') != expected
                or restored.full_tactic_demonstration_initialization.get('retreat_path_none_supervision') != expected):
            raise RuntimeError('Partial supervision provenance did not survive checkpoint roundtrip')
    prepare_full_tactics_checkpoint(restored, saved_metadata["normalization"]["config"], normalization, migrate=False)
    if files(source) != source_files:
        raise RuntimeError("Source checkpoint files changed during roundtrip verification")
    if legacy_teacher is not None and files(teacher_path)!=teacher_files:
        raise RuntimeError('Legacy reference checkpoint files changed during roundtrip verification')
    verification = {"checkpoint_file_hashes_verified_by_load_checkpoint": True,
                    "parameter_and_Adam_roundtrip_exact": True, "source_files_unchanged": True,
                    "training_scope_and_requires_grad_roundtrip_exact": True,
                    'sampling_and_scenario_RNG_roundtrip_exact':True,
                    'protected_parameters_and_Adam_unchanged':True,'critic_values_exact':True,
                    'legacy_action_head_allowed_to_change':train_legacy_action_head,
                    "PPO_counters_unchanged": counters, "policy_version": target_version,
                    "resume_compatible_with_full_tactics_train_live": True}
    if retreat_path_none_movement_only:
        verification['partial_supervision_provenance_roundtrip_exact'] = True
    (staging / "initialization_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    os.rename(staging, destination)
    return {"output": str(destination), "source_policy_version":source_version,"policy_version": target_version,
            "demonstration_optimizer_updates": updates,"initial_fit": initial_fit, "final_fit": final_fit,
            'demonstration_movement_drift':demo_movement_drift,'anchor_movement_drift':anchor_movement_drift,
            'legacy_anchor_initial_fit':legacy_initial_fit,'legacy_anchor_final_fit':legacy_final_fit,
            "verification": verification}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=740321)
    parser.add_argument("--balance-tactics", action='store_true')
    parser.add_argument('--anchor-dataset',type=Path,help='Fixed real obs/masks and matching provenance manifest')
    parser.add_argument('--anchor-coefficient',type=float,default=0.,help='Anchor KL strength; zero measures drift only')
    parser.add_argument('--legacy-reference-checkpoint',type=Path,help='Optional frozen v176 direction/sprint and conditional None/Roll/Light teacher; requires anchors')
    parser.add_argument('--train-legacy-action-head',action='store_true',
        help='Joint BC also updates existing v1 legacy16 or v2 legacy15 action_net weight/bias; preserves separate Adam clocks and freezes legacy actor/critic encoders and value')
    parser.add_argument('--train-tactic-only-residual',action='store_true',
        help='Only fit explicitly migrated 15-logit tactic residual; movement labels are gate context, never supervised')
    parser.add_argument('--train-sprint-tactic-residuals',action='store_true',
        help='Fit separate Sprint3 and existing tactic15 residuals only; no direction/encoder/head/value learning')
    parser.add_argument('--retreat-path-none-movement-only',action='store_true',
        help='Explicit partial BC: verified merged retreat/turn/approach None teaches direction/Sprint only; original and attack-window None remain joint; requires hashed teacher provenance')
    parser.add_argument('--heldout-dataset',type=Path,
        help='Caller-split independent demonstration chains; read-only initial/final fit, never an optimizer input')
    parser.add_argument('--policy-version',type=int,help='Defaults to source policy version + 1; must be greater than source')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Demonstration initialization CLI requires CUDA; no CPU fallback")
    result = initialize(args.source_checkpoint, args.dataset, args.output, epochs=args.epochs,
                        batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed, device="cuda",
                        balance_tactics=args.balance_tactics,anchor_dataset=args.anchor_dataset,
                        anchor_coefficient=args.anchor_coefficient,policy_version=args.policy_version,
                        legacy_reference_checkpoint=args.legacy_reference_checkpoint,
                        train_legacy_action_head=args.train_legacy_action_head,
                        train_tactic_only_residual=args.train_tactic_only_residual,heldout_dataset=args.heldout_dataset,
                        train_sprint_tactic_residuals=args.train_sprint_tactic_residuals,
                        retreat_path_none_movement_only=args.retreat_path_none_movement_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

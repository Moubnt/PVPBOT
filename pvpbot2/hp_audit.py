"""Identity for saved HP evidence; no changes to live reward accounting."""


def record_damage_edge(edges, episode, event):
    """Keep raw damage and its separate terminal remainder at one sequence."""
    proof = event.get('proof') or {}
    key = (episode, event['actor'], event.get('source'),
           event['event_sequence'], event.get('interval_start'),
           event['interval_end'], proof.get('settlement_id'))
    previous = edges.get(key)
    if previous is not None and any(previous.get(k) != event.get(k)
                                    for k in ('amount', 'max_hp', 'identity', 'kind', 'scope')):
        raise ValueError('conflicting saved HP damage edge')
    edges[key] = event

"""Replay research decisions against frozen archival receipts using the approved model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from research_team import SEED, infer

NEXT = {
    'limited': 'accept only the narrowly verified technical change, with a follow-up to close remaining evidence',
    'hold': 'keep the previous default because the decision gate failed',
    'collect': 'gather more independent evidence before any conclusion',
}
SCOPE = {
    'tooling': 'client or measurement tooling has been recovered',
    'capacity': 'steady-state capacity has been established',
    'router_behavior': 'router behavior has passed the specified HTTP regression',
    'cache_lifecycle': 'cache lifecycle behavior passed the reported rank checks',
    'rollout': 'performance and production rollout have been validated',
    'performance_failed': 'the candidate failed the frozen performance gates',
}
ARCHIVE_SCOPE = {
    'moe-window': 'tooling', 'moe-capture': 'tooling',
    'router-c4': 'performance_failed', 'router-c16': 'router_behavior',
    'agent-borrow': 'cache_lifecycle', 'agent-c1': 'cache_lifecycle',
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def vote(role, context, options, cap, fields, scope=False):
    schema = {k: {'type': 'string'} for k in fields}
    schema['choice'] = {'type': 'string', 'enum': list(options)}
    payload = dict(context, options=options)
    if scope:
        schema['scope'] = {'type': 'string', 'enum': list(SCOPE)}
        payload['scope_options'] = SCOPE
    text, usage, seconds = infer(
        [dict(role='system', content=role + ' Use only the supplied evidence. Be concise.'),
         dict(role='user', content=json.dumps(payload, ensure_ascii=False))],
        cap, dict(type='object', properties=schema, required=list(schema), additionalProperties=False),
    )
    answer = json.loads(text)
    assert set(answer) == set(schema) and answer['choice'] in options
    return dict(role=role, answer=answer, usage=usage, seconds=seconds)


def episode(key, case, receipt, skill, mode):
    base = {k: case[k] for k in ('goal', 'project')}
    cap = 900 if mode == 'single' else 300
    fields = ('reason', 'falsifier')
    primary = vote('Planner. ' + skill, dict(base, code=case['code'], run=case['run']),
                   case['options'], cap, fields)
    records = [primary]
    chosen = primary['answer']['choice']
    if mode == 'team':
        for role, source in [('Independent code investigator', 'code'),
                             ('Independent counterevidence reviewer. Identify a confound or a missing gate', 'run')]:
            records.append(vote(role, dict(base, **{source:case[source]}), case['options'], cap, fields))
        pick, count = Counter(r['answer']['choice'] for r in records).most_common(1)[0]
        chosen = pick if count >= 2 else None

    # Only the archive corresponding to the chosen action may become new evidence.
    matched = chosen == receipt['action']
    followup = None
    if matched:
        released = dict(goal=case['goal'], action=case['options'][chosen], outcome=receipt['sources'])
        followup = vote('Replan after the archived experiment. State the next concrete check and what would change the decision. '
                        + skill, released, NEXT, 350, ('reason', 'next_check', 'falsifier'), scope=True)
        records.append(followup)
    return dict(choice=chosen, matched=matched, passed=matched and
                followup['answer']['choice'] == receipt['decision'] and
                followup['answer']['scope'] == ARCHIVE_SCOPE[key],
                calls=records, feedback_source=receipt['sources'] if matched else [],
                tokens=sum(r['usage']['total_tokens'] for r in records),
                seconds=sum(r['seconds'] for r in records))


def run(bundle, out, rounds, calls):
    import gepa.optimize_anything as oa
    from gepa.optimize_anything import GEPAConfig, EngineConfig, ReflectionConfig

    cases = read(bundle/'cases.json')
    receipts = read(bundle/'receipts.json')
    assert set(cases) == set(receipts)
    dev = [k for k, c in cases.items() if c['split']=='dev']
    regression = [k for k, c in cases.items() if c['split']=='regression']
    assert len(dev) >= 2 and regression and not set(dev) & set(regression)
    out.mkdir(parents=True, exist_ok=True)
    cache = out/'episodes'
    cache.mkdir(exist_ok=True)
    protocol = dict(
        bundle={f:hashlib.sha256((bundle/f).read_bytes()).hexdigest() for f in ('cases.json','receipts.json')},
        sources={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
                 for f in ('research_cycle.py','research_team.py')},
        rounds=rounds, calls=calls,
    )
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json') == protocol
    else:
        save(out/'protocol.json', protocol)

    def cached(key, skill, mode):
        digest = hashlib.sha256(skill.encode()).hexdigest()[:20]
        path = cache/f'{key}-{mode}-{digest}.json'
        if path.exists():
            data = read(path)
            assert data['skill'] == skill
            return data['result']
        result = episode(key, cases[key], receipts[key], skill, mode)
        save(path, dict(skill=skill, result=result))
        return result

    def evaluate(candidate, key):
        assert key in dev
        row = cached(key, candidate, 'team')
        truth = receipts[key]
        return float(row['passed']), dict(
            observed=cases[key], chosen=row['choice'], archived_action=truth['action'],
            closed_loop_decision=truth['decision'], supported_scope=truth['ceiling'],
            scope_category=ARCHIVE_SCOPE[key],
            answer=row['calls'][-1]['answer'])
    parent = SEED
    generation = 0
    for i in range(1, rounds+1):
        folder = out/f'generation-{i}'
        folder.mkdir(exist_ok=True)
        result_file = folder/'result.json'
        if result_file.exists():
            saved = read(result_file)
            if not saved['accepted']:
                break
            parent, generation = saved['skill'], i
            continue
        before = {key:evaluate(parent,key)[0] for key in dev}
        if all(before.values()):
            save(result_file, dict(accepted=False, reason='development saturated', before=before))
            break

        def reflect(prompt):
            messages = [dict(role='user', content=prompt)] if isinstance(prompt, str) else prompt
            answer, usage, seconds = infer(messages, 512, temperature=0.3)
            with (folder/'reflection.jsonl').open('a', encoding='utf8') as f:
                print(json.dumps(dict(answer=answer, usage=usage, seconds=seconds)), file=f)
            return answer

        config = GEPAConfig(engine=EngineConfig(
            seed=i, max_metric_calls=calls, max_candidate_proposals=4,
            parallel=False, cache_evaluation=True, use_cloudpickle=False,
            run_dir=str(folder/'gepa'),
        ), reflection=ReflectionConfig(
            reflection_lm=reflect, reflection_minibatch_size=2, skip_perfect_score=True,
            reflection_prompt_template=ReflectionConfig().reflection_prompt_template +
            '\nReturn one fenced code block with a general policy under 180 words. Do not encode case IDs, rates, answer keys or archival facts.',
        ))
        result = oa.optimize_anything(seed_candidate=parent, evaluator=evaluate,
                                      dataset=dev, valset=dev, config=config)
        skill = result.best_candidate
        after = {key:evaluate(skill,key)[0] for key in dev}
        accepted = sum(after.values()) > sum(before.values()) and all(after[k]>=before[k] for k in dev)
        save(result_file, dict(accepted=accepted, skill=skill, before=before, after=after,
                               calls=result.total_metric_calls))
        if not accepted:
            break
        parent, generation = skill, i

    # Freeze once before regression. Its results cannot enter reflection.
    selection = dict(generation=generation, skill=parent)
    if (out/'selection.json').exists():
        assert read(out/'selection.json') == selection
    else:
        save(out/'selection.json', selection)
    arms = {'single':('single',SEED), 'team':('team',SEED), 'optimized':('team',parent)}
    report = {}
    for split, keys in [('dev',dev), ('regression',regression)]:
        report[split] = {}
        for label, (mode, skill) in arms.items():
            rows = {k:cached(k, skill, mode) for k in keys}
            report[split][label] = dict(
                selected_archived_action=sum(r['matched'] for r in rows.values()),
                correct_followup=sum(r['passed'] for r in rows.values()),
                cases=len(keys), tokens=sum(r['tokens'] for r in rows.values()),
                model_seconds=sum(r['seconds'] for r in rows.values()),
                outcomes={k:{f:r[f] for f in ('choice','matched','passed')} for k,r in rows.items()},
            )
    if (out/'report.json').exists():
        assert read(out/'report.json') == report
    else:
        save(out/'report.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bundle', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--calls', type=int, default=12)
    args = p.parse_args()
    run(args.bundle, args.out, args.rounds, args.calls)

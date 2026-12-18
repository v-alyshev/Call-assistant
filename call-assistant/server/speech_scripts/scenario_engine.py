"""Contextual candidate preparation. Does not classify intent or rank scripts."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from string import Formatter
from typing import Mapping

DEFAULT_PATH = Path(__file__).with_name('scenarios.json')
INTENTS = {'cancel', 'price', 'other'}
TONES = {'neutral', 'empathic', 'consultative', 'concise', 'formal'}
TOKEN = re.compile(r'^[a-z][a-z0-9_]*$')


class ScenarioError(ValueError):
    """Invalid catalog, transition or candidate selection."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ScenarioError(message)


class ScenarioCatalog:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.data = json.loads(Path(path).read_text(encoding='utf-8'))
        self._validate()

    def _validate(self):
        require(isinstance(self.data, dict) and set(self.data) == INTENTS,
                'Expected exactly cancel, price, other')
        ids = set()
        for intent, scenario in self.data.items():
            stages = scenario['stages']
            require(scenario['initial'] in stages, f'{intent}: invalid initial stage')
            reachable = {scenario['initial']}
            while True:
                expanded = reachable | {target for name in reachable for target in
                                         stages[name]['transitions'].values() if target in stages}
                if expanded == reachable:
                    break
                reachable = expanded
            require(reachable == set(stages), f'{intent}: unreachable stage')
            for name, stage in stages.items():
                require(bool(TOKEN.fullmatch(name)), f'{intent}: invalid stage name')
                require(3 <= len(stage['scripts']) <= 5, f'{intent}/{name}: expected 3–5 scripts')
                for event, target in stage['transitions'].items():
                    require(bool(TOKEN.fullmatch(event)) and target in stages,
                            f'{intent}/{name}: invalid transition {event}')
                for script in stage['scripts']:
                    sid = script['script_id']
                    require(bool(TOKEN.fullmatch(sid)) and sid not in ids,
                            f'Invalid or duplicate script_id: {sid}')
                    ids.add(sid)
                    require(script['tone'] in TONES, f'{sid}: invalid tone')
                    require(isinstance(script['text'], str) and bool(script['text'].strip()),
                            f'{sid}: empty text')
                    if 'template' in script:
                        fields = list(Formatter().parse(script['template']))
                        require(all(f is None or (f == 'service' and not spec and not conv)
                                    for _, f, spec, conv in fields), f'{sid}: unsupported template')
                        require(any(f == 'service' for _, f, _, _ in fields), f'{sid}: missing field')

    def stage(self, intent: str, name: str) -> dict:
        try:
            return self.data[intent]['stages'][name]
        except KeyError as exc:
            raise ScenarioError(f'Unknown intent/stage: {intent}/{name}') from exc

    def export_mab(self, path: str | Path) -> Path:
        """Produce exactly the three-field format expected by ScriptCatalog."""
        output = {intent: [{k: s[k] for k in ('script_id', 'tone', 'text')}
                           for stage in scenario['stages'].values() for s in stage['scripts']]
                  for intent, scenario in self.data.items()}
        p = Path(path)
        p.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return p


@dataclass
class DialogueState:
    call_id: str
    intent: str
    stage: str
    used: set[str] = field(default_factory=set)


class ScenarioEngine:
    def __init__(self, catalog: ScenarioCatalog | None = None):
        self.catalog = catalog or ScenarioCatalog()

    def start(self, call_id: str, intent: str) -> DialogueState:
        require(bool(call_id.strip()), 'Empty call_id')
        require(intent in self.catalog.data, f'Unknown intent: {intent}')
        return DialogueState(call_id, intent, self.catalog.data[intent]['initial'])

    def events(self, state: DialogueState) -> list[str]:
        return list(self.catalog.stage(state.intent, state.stage)['transitions'])

    def advance(self, state: DialogueState, event: str) -> None:
        transitions = self.catalog.stage(state.intent, state.stage)['transitions']
        require(event in transitions, f'Event {event!r} is not allowed in {state.stage}')
        state.stage = transitions[event]

    def candidates(self, state: DialogueState) -> list[str]:
        """Only current-stage and not actually used scripts. No rank or score."""
        stage = self.catalog.stage(state.intent, state.stage)
        return [s['script_id'] for s in stage['scripts'] if s['script_id'] not in state.used]

    def mark_used(self, state: DialogueState, script_id: str) -> None:
        require(script_id in self.candidates(state), f'Script not available: {script_id}')
        state.used.add(script_id)

    def render(self, state: DialogueState, script_id: str,
               fields: Mapping[str, str] | None = None) -> str:
        """Render after selection, never claim an action has already been completed."""
        require(script_id in self.candidates(state), f'Script not available: {script_id}')
        s = next(s for s in self.catalog.stage(state.intent, state.stage)['scripts']
                 if s['script_id'] == script_id)
        service = (fields or {}).get('service', '')
        if 'template' in s and isinstance(service, str):
            service = service.strip()
            if 0 < len(service) <= 80 and all(c.isprintable() for c in service) and not any(
                c in service for c in '{}«»<>'):
                return s['template'].format(service=service)
        return s['text']

    def hints(self, state: DialogueState, turn_id: str, fields=None):
        """Prepare server hint dictionaries; no scoring or emotion rules."""
        stage = self.catalog.stage(state.intent, state.stage)
        by_id = {s['script_id']: s for s in stage['scripts']}
        return [dict(hint_id=f'{turn_id}-{sid}', script_id=sid,
                     turn_id=turn_id, rule_id=f'FSM-{state.intent}-{state.stage}',
                     rule_name=stage['description'], text=self.render(state, sid, fields),
                     tone=by_id[sid]['tone'], score=1.0, level='B', advice='', status='active')
                for sid in self.candidates(state)]

    def recommend(self, bandit, state: DialogueState, pad, confidence=1.0, top_k=3):
        """Standalone demonstration of the server's ID-only MAB contract."""
        hints = self.hints(state, 'demo')
        if not hints:
            return None
        by_id = {h['script_id']: h for h in hints}
        result = bandit.recommend(intent=state.intent, pad=pad, confidence=confidence,
                                  candidate_scripts=list(by_id), top_k=min(top_k, len(hints)))
        for rec in result['recommendations']:
            h = by_id[rec['script_id']]
            rec.update(text=h['text'], tone=h['tone'])
        return result

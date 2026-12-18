"""Validate, export, inspect or interactively rehearse scenarios (no ML required)."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from scenario_engine import ScenarioCatalog, ScenarioEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("scenarios.json"))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('validate')
    exp = sub.add_parser('export'); exp.add_argument('path', type=Path)
    preview = sub.add_parser('preview'); preview.add_argument('intent', choices=['cancel','price','other'])
    demo = sub.add_parser('demo'); demo.add_argument('intent', choices=['cancel','price','other'])
    demo.add_argument('--mab', action='store_true', help='Use real MAB (requires numpy)')
    add = sub.add_parser('add', help='Add a new variant (up to 5 per stage)')
    add.add_argument('intent', choices=['cancel','price','other'])
    add.add_argument('stage'); add.add_argument('script_id'); add.add_argument('tone'); add.add_argument('text')
    args = parser.parse_args()
    catalog = ScenarioCatalog(args.catalog)
    if args.command == 'validate':
        for intent, item in catalog.data.items():
            print(intent, len(item['stages']), sum(len(s['scripts']) for s in item['stages'].values()))
        print('OK')
    elif args.command == 'export':
        print(catalog.export_mab(args.path))
    elif args.command == 'add':
        stage = catalog.stage(args.intent, args.stage)
        stage['scripts'].append({'script_id': args.script_id, 'tone': args.tone, 'text': args.text})
        # Validate a temporary file before changing the source; a failed check leaves it intact.
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.catalog.parent,
                                         delete=False) as handle:
            tmp = Path(handle.name)
            json.dump(catalog.data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        try:
            ScenarioCatalog(tmp)
            os.replace(tmp, args.catalog)
        finally:
            tmp.unlink(missing_ok=True)
        print('Added', args.script_id)
    elif args.command == 'preview':
        for name, stage in catalog.data[args.intent]['stages'].items():
            print(f'\n{name}: {stage["description"]}')
            for s in stage['scripts']:
                print(f'  {s["script_id"]}: {s["text"]}')
            print('  Events:', ', '.join(stage['transitions']) or 'terminal')
    else:
        engine = ScenarioEngine(catalog)
        state = engine.start('demo', args.intent)
        with tempfile.TemporaryDirectory() as tmp:
            bandit = None
            if args.mab:
                from mab_module.mab_core import CallCenterBandit
                p = Path(tmp)
                bandit = CallCenterBandit(scripts_path=None,
                                          storage_path=p/'weights.json', log_path=p/'history.jsonl')
            while True:
                print(f'\nStage: {state.stage}')
                ids = engine.candidates(state)
                if bandit and ids:
                    result = engine.recommend(bandit, state, {'P':-0.4,'A':0.5,'D':0.0})
                    ids = [r['script_id'] for r in result['recommendations']]
                for i, sid in enumerate(ids, 1):
                    print(f'{i}. {engine.render(state, sid)}')
                events = engine.events(state)
                print('Events:', ', '.join(events) or 'terminal')
                try:
                    command = input('Number = used phrase; event = next stage; q = quit: ').strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if command == 'q': break
                if command in events: engine.advance(state, command)
                elif command.isdigit() and 1 <= int(command) <= len(ids):
                    engine.mark_used(state, ids[int(command)-1])
                else: print('Unknown command')


if __name__ == '__main__':
    main()

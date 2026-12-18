import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from scenario_engine import ScenarioCatalog, ScenarioEngine, ScenarioError, DEFAULT_PATH
from mab_module.mab_core import CallCenterBandit


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.engine = ScenarioEngine()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def test_catalog_export(self):
        data = json.loads(self.engine.catalog.export_mab(self.path/'scripts.json').read_text())
        self.assertEqual(set(data), {'cancel','price','other'})
        self.assertEqual(sum(map(len,data.values())), 42)
        for scripts in data.values():
            for script in scripts:
                self.assertEqual(set(script), {'script_id','tone','text'})

    def test_cancel_no_retention_without_consent(self):
        s = self.engine.start('call1','cancel')
        self.engine.advance(s,'confirm_cancel')
        self.assertEqual(s.stage,'procedure')
        self.assertTrue(all('procedure' in i for i in self.engine.candidates(s)))
        with self.assertRaises(ScenarioError): self.engine.advance(s,'consider_options')
        self.engine.advance(s,'procedure_explained')
        self.assertEqual(s.stage,'finish')

    def test_cancel_voluntary_options(self):
        s = self.engine.start('call1','cancel')
        self.engine.advance(s,'consider_options')
        self.assertEqual(s.stage,'options')
        self.engine.advance(s,'confirm_cancel')
        self.assertEqual(s.stage,'procedure')

    def test_price_review(self):
        s = self.engine.start('call2','price')
        self.engine.advance(s,'charge_identified')
        self.engine.advance(s,'needs_escalation')
        self.assertEqual(s.stage,'escalate')
        self.engine.advance(s,'review_explained')
        self.assertEqual(s.stage,'finish')

    def test_other_technical_cycle(self):
        s = self.engine.start('call3','other')
        self.engine.advance(s,'technical_issue_confirmed')
        self.engine.advance(s,'check_attempted')
        self.engine.advance(s,'problem_persists')
        self.assertEqual(s.stage,'diagnose')
        self.engine.advance(s,'needs_escalation')
        self.engine.advance(s,'ready_to_close')
        self.assertEqual(s.stage,'finish')

    def test_other_non_technical(self):
        s = self.engine.start('call3','other')
        self.assertFalse(any('diagnose' in x for x in self.engine.candidates(s)))
        self.engine.advance(s,'ready_to_close')
        self.assertEqual(s.stage,'finish')

    def test_no_repetition_and_isolation(self):
        a = self.engine.start('a','price'); b = self.engine.start('b','price')
        ids = self.engine.candidates(a)
        for sid in ids: self.engine.mark_used(a,sid)
        self.assertEqual(self.engine.candidates(a),[])
        self.assertEqual(self.engine.candidates(b),ids)
        with self.assertRaises(ScenarioError): self.engine.mark_used(a,ids[0])

    def test_template_fallback(self):
        s = self.engine.start('a','cancel'); self.engine.advance(s,'confirm_cancel')
        sid = self.engine.candidates(s)[-1]
        baseline = self.engine.render(s,sid)
        self.assertIn('Интернет',self.engine.render(s,sid,{'service':'Интернет'}))
        self.assertEqual(self.engine.render(s,sid,{'service':'bad\nname'}), baseline)
        self.assertEqual(self.engine.render(s,sid,{'service':'{x}'}), baseline)

    def test_reject_unknown_intent_event_script(self):
        with self.assertRaises(ScenarioError): self.engine.start('a','unknown')
        s = self.engine.start('a','price')
        with self.assertRaises(ScenarioError): self.engine.advance(s,'ready_to_close')
        with self.assertRaises(ScenarioError): self.engine.render(s,'fake')

    def test_reject_duplicate_ids(self):
        data = json.loads(DEFAULT_PATH.read_text())
        scripts = data['price']['stages']['clarify']['scripts']
        scripts[1]['script_id'] = scripts[0]['script_id']
        p = self.path/'bad.json'; p.write_text(json.dumps(data))
        with self.assertRaises(ScenarioError): ScenarioCatalog(p)

    def test_mab_every_stage(self):
        bandit = CallCenterBandit(scripts_path=None,
                                  storage_path=self.path/'weights.json',log_path=self.path/'history.jsonl')
        from scenario_engine import DialogueState
        for intent, scenario in self.engine.catalog.data.items():
            for stage in scenario['stages']:
                with self.subTest(intent=intent,stage=stage):
                    state = DialogueState('call',intent,stage)
                    ids = self.engine.candidates(state)
                    for pad in ({'P':-.7,'A':.8,'D':-.1},{'P':.4,'A':-.2,'D':.3}):
                        rec = self.engine.recommend(bandit,state,pad)
                        self.assertEqual(len(rec['recommendations']),3)
                        self.assertEqual({r['script_id'] for r in rec['recommendations']},set(ids))
                        self.assertTrue(all(r['text'] for r in rec['recommendations']))
                    for sid in ids: self.engine.mark_used(state,sid)
                    self.assertIsNone(self.engine.recommend(bandit,state,{'P':0,'A':0,'D':0}))

    def test_mab_without_catalog(self):
        bandit=CallCenterBandit(scripts_path=None,storage_path=self.path/'w.json',log_path=self.path/'l.jsonl')
        state=self.engine.start('x','other')
        result=self.engine.recommend(bandit,state,None,0.0)
        self.assertEqual(set(self.engine.candidates(state)), {r['script_id'] for r in result['recommendations']})
        self.assertTrue(all(r['text'] and r['tone'] for r in result['recommendations']))

    def test_server_hint_contract(self):
        state=self.engine.start('x','cancel')
        hints=self.engine.hints(state,'x-1')
        self.assertEqual(len(hints),3)
        self.assertEqual([h['script_id'] for h in hints],self.engine.candidates(state))
        self.assertEqual(len({h['hint_id'] for h in hints}),3)
        self.assertEqual(set(hints[0]),{'hint_id','script_id','turn_id','rule_id','rule_name','text','tone','score','level','advice','status'})
        self.assertEqual([h['script_id'] for h in hints],[h['script_id'] for h in self.engine.hints(state,'x-2')])
        self.engine.mark_used(state,hints[0]['script_id'])
        self.assertEqual(len(self.engine.hints(state,'x-3')),2)

    def test_cli_add_and_rollback(self):
        p=self.path/'catalog.json'; p.write_bytes(DEFAULT_PATH.read_bytes())
        cmd=[sys.executable,str(DEFAULT_PATH.with_name('scenario_cli.py')),'--catalog',str(p),'add','other','clarify']
        result=subprocess.run(cmd+['ctx_other_clarify_04','neutral','Уточните ваш вопрос.'],capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        before=p.read_bytes()
        result=subprocess.run(cmd+['ctx_other_clarify_04','neutral','Дубликат'],capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(p.read_bytes(),before)
        self.assertEqual(len(ScenarioCatalog(p).data['other']['stages']['clarify']['scripts']),4)


if __name__ == '__main__': unittest.main(verbosity=2)

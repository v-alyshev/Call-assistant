import sys, unittest, asyncio
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'client'),str(ROOT/'server')]
from prosody_stream import ProsodyStream, AcousticWindow
from phrase_pad import PhrasePADAligner
from pad_mapping import PADResult

class Integration(unittest.TestCase):
    def test_isolation_and_silence(self):
        a,b=ProsodyStream(),ProsodyStream()
        for i in range(4):
            w=a.feed(np.zeros(48000,dtype=np.int16))[0]
            self.assertIsNone(w.arousal)
        self.assertEqual(len(a.baseline.history),0)
        self.assertEqual(b.samples,0)
    def test_block_boundaries(self):
        s=ProsodyStream()
        self.assertEqual(s.feed(np.zeros(47000,dtype=np.int16)),[])
        w=s.feed(np.zeros(50000,dtype=np.int16))
        self.assertEqual([(x.start,x.end) for x in w],[(0,3),(3,6)])
        self.assertEqual(len(s.buffer),1000)
    def record(self, acoustic=True, weight=.5):
        out=[]; a=PhrasePADAligner('REMOTE',emit=out.append,prosody_weight=weight)
        if acoustic: a.add_acoustic([AcousticWindow(0,3,-.4,{})])
        a.add_phrase(0,3,'Тестовая фраза')
        a.add_window(0,4,PADResult(-.3,.6,.2,.9))
        return out[0]
    def test_fusion(self):
        r=self.record(); self.assertEqual(r['pad'],{'P':-.3,'A':.1,'D':.2})
        self.assertEqual(r['extra']['prosody']['coverage'],1)
    def test_fallback(self):
        self.assertEqual(self.record(False)['pad']['A'],.6)
        self.assertEqual(self.record(True,0)['pad']['A'],.6)
    def test_server(self):
        import httpx, emr
        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=emr.app),base_url='http://test') as c:
                r=self.record(); r['call_id']='prosody-integration-test'
                for k in ('top_emotion','emotions','windows'):
                    r['extra'][k]=r.pop(k)
                response=await c.post('/api/phrase',json=r)
                self.assertEqual(response.status_code,200,response.text)
                self.assertAlmostEqual(response.json()['client_state']['A'],.1,places=3)
        asyncio.run(run())
if __name__=='__main__': unittest.main()

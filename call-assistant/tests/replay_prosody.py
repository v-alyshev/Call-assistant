"""Offline real audio + simulated WavLM and ASR, no model downloads."""
import sys, asyncio, json
from pathlib import Path
import numpy as np
import soundfile as sf
import httpx
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'client'),str(ROOT/'server')]
from prosody_stream import ProsodyStream
from phrase_pad import PhrasePADAligner
from pad_mapping import PADResult
import emr
async def main(path):
    pcm,sr=sf.read(path,dtype='int16'); assert sr==16000 and pcm.ndim==1
    stream=ProsodyStream(); out=[]
    aligner=PhrasePADAligner('REMOTE',emit=out.append,prosody_weight=.5)
    for i in range(0,len(pcm),48000):
        for w in stream.feed(pcm[i:i+48000]):
            aligner.add_acoustic([w])
            aligner.add_phrase(w.start,w.end,'Тестовая реплика (не транскрипция)')
            aligner.add_window(w.start,w.end,PADResult(-.3,.6,.2,.9))
    count=0; changed=0
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=emr.app),base_url='http://test') as c:
        for r in out:
            if 'prosody' not in r.get('extra',{}): continue
            r['call_id']='offline-prosody-test'
            for k in ('top_emotion','emotions','windows'): r['extra'][k]=r.pop(k)
            response=await c.post('/api/phrase',json=r); response.raise_for_status(); count+=1
            changed+=r['pad']['A']!=.6
    print(json.dumps({'chunks':len(out),'acoustic_scores':count,'http_200':count,'changed_A':changed}))
if __name__=='__main__': asyncio.run(main(sys.argv[1]))

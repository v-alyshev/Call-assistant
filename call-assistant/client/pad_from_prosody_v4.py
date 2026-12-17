"""Experimental streaming prosody arousal; input mono PCM at 16 kHz."""
from collections import deque
import numpy as np
import parselmouth
import webrtcvad
from pad_from_prosody_v2 import robust_stats

SR=16000
FLOORS={'f0':5.,'tempo':.5,'energy':.005}
WEIGHTS={'f0':.4,'tempo':.35,'energy':.25}

def extract(y, start=0., words=None, vad_mode=2):
    y=np.asarray(y,dtype=float)
    if y.ndim!=1 or not len(y) or not np.isfinite(y).all():
        raise ValueError('Expected finite mono audio')
    duration=len(y)/SR
    n=320
    pcm=(np.clip(y,-1,1)*32767).astype('<i2')
    vad=webrtcvad.Vad(vad_mode)
    mask=np.array([vad.is_speech(pcm[i:i+n].tobytes(),SR) for i in range(0,len(y)-n+1,n)],dtype=bool)
    speech=float(mask.sum()*n/SR)
    samples=y[:len(mask)*n].reshape(-1,n)[mask].ravel()
    energy=float(np.sqrt(np.mean(samples**2))) if len(samples) else None
    f0=None
    if speech>=.3 and duration>=.1:
        pitch=parselmouth.Sound(y,sampling_frequency=SR).to_pitch(time_step=.01,pitch_floor=75,pitch_ceiling=500)
        f=pitch.selected_array['frequency']; idx=(pitch.xs()*SR/n).astype(int)
        inside=(idx>=0)&(idx<len(mask)); keep=np.zeros(len(f),dtype=bool); keep[inside]=mask[idx[inside]]
        voiced=f[(f>0)&keep]
        if len(voiced)>=10: f0=float(np.median(voiced))
    count=None if words is None else sum(start<= (w['start']+w['end'])/2 <start+duration for w in words)
    tempo=count/duration if count is not None and speech>=.3 else None
    return dict(duration=duration,speech_duration=speech,speech_ratio=speech/duration,pause_duration=duration-speech,f0=f0,energy=energy,tempo=tempo,word_count=count,valid=speech>=.3 and f0 is not None and energy is not None and energy>0)

class Baseline:
    def __init__(self,window=60,adaptive=False):
        if not 30<=window<=60: raise ValueError('window must be 30–60 s')
        self.window=window; self.adaptive=adaptive; self.history=deque(); self.fixed=None
    def process(self,t,features):
        while self.history and self.history[0][0]<t-self.window: self.history.popleft()
        stats=self.fixed if not self.adaptive else None
        if stats is None:
            stats={}
            for k in FLOORS:
                vals=[f[k] for _,f in self.history if f.get(k) is not None and (f[k]>=0 if k=="tempo" else f[k]>0)]
                if len(vals)>=3: stats[k]=robust_stats(vals,FLOORS[k])
            if not self.adaptive and {'f0','energy'}<=stats.keys(): self.fixed=stats
        z={k:float(np.clip((features[k]-c)/s,-4,4)) for k,(c,s) in stats.items() if features.get(k) is not None and (features[k]>=0 if k=="tempo" else features[k]>0)}
        score=float(np.tanh(sum(WEIGHTS[k]*v for k,v in z.items())/sum(WEIGHTS[k] for k in z)/2)) if features['valid'] and {'f0','energy'}<=z.keys() else None
        if features['valid']: self.history.append((t,features.copy()))
        return score,z

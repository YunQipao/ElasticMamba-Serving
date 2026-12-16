"""Deterministic SVG summaries, regenerated from aggregate JSON."""
from pathlib import Path
import json

D=Path('research/phase16/evidence')
def load(name):return json.loads((D/(name+'.json')).read_bytes())


def figure():
    l=load('lifecycle')
    t=load('transfer')
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="650" viewBox="0 0 940 650">',
         '<rect width="940" height="650" fill="white"/>',
         '<g font-family="Arial, sans-serif" fill="#142e40">']
    def label(x,y,s,size=15,weight=400,color='#142e40'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')
    label(32,40,'Active storage at the same history budget',25,700)
    label(32,67,'370M P10  •  128 families per field  •  fixed 32-token delay plus question  •  single-query accuracy')
    for x,field in [(264,'color'),(605,'number')]:
        label(x,106,field.title(),18,700)
        for i,(k,name) in enumerate([('Pfull_f32','Full 128 · FP32'),('Pfull_f16','Full 128 · FP16'),
                                     ('Pnative_f32','Native 64 · FP32'),('Pbass_f32','BASS 64 · FP32')]):
            row=l[f'main_{k}_{field}_32']
            m,lo,hi=row['single']
            y=139+i*45
            if field=='color':
                label(32,y,name,15,600)
                label(178,y,'%.2f MiB'%(row['payload']/2**20),13)
            hue=['#617087','#006e72','#a44b24','#8563a4'][i]
            out.append(f'<rect x="{x}" y="{y-14}" width="{m*252}" height="18" fill="{hue}" rx="2"/>')
            out.append(f'<path d="M{x+252*lo} {y-5}H{x+252*hi}M{x+252*lo} {y-11}v12M{x+252*hi} {y-11}v12" stroke="#101923" stroke-width="2"/>')
            label(x+263,y,'%.1f%%'%(m*100),15,600,hue)
    label(32,315,'Whiskers show descriptive family-bootstrap 95% intervals. Paired superiority uses adjusted intervals.',14)
    out.append('<path d="M32 342H908" stroke="#bcc9cf"/>')
    label(32,387,'Boundary error decays while repeated writes add noise',23,700)
    label(32,416,'Stored-state read error  •  sampled layers and channels  •  fixed features  •  linear scale × 1,000,000')
    for i,(key,name) in enumerate([('once','Boundary FP16'),('f16','Every step FP16'),('sr','Every step SR')]):
        for j,n in enumerate((32,64)):
            v=t[key+str(n)]['avg']*1e6
            y=455+59*i+19*j
            if j==0:label(32,y+8,name,15,600)
            label(186,y,str(n)+' steps',13)
            out.append(f'<rect x="260" y="{y-11}" width="{2*v}" height="13" fill="{["#829db1","#12556a"][j]}"/>')
            label(270+2*v,y,'%.2f'%v,13)
    label(32,630,'SR = software stochastic rounding. These read errors are not quality scores or latency measurements.',14)
    out.append('</g></svg>')
    (D/'lifecycle.svg').write_text('\n'.join(out)+'\n')


if __name__=='__main__':figure()

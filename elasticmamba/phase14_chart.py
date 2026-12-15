"""Render the public D1 figure from the frozen aggregate alone."""
from pathlib import Path
import json


def chart(data):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 558" role="img">',
           '<title>Why mean margin loss and wrong choices tell different stories</title>',
           '<desc>Native64 loses less mean margin but makes more new errors than Full on color and number. Relations reverse. Calibrated common support is too small.</desc>',
           '<rect width="1080" height="558" rx="12" fill="#f8fafc"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#152e42">']
    def label(x,y,s,size=15,weight=400,anchor='start',color='#152e42'):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')
    def line(x,y,x2,y2,c,w=1):
        parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none"/>')
    def point(x,y,c,hollow=False):
        parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{("#fff" if hollow else c)}" stroke="{c}" stroke-width="2.5"/>')
    label(34,43,'Smaller mean margin losses can still lead to more errors',26,700)
    label(34,73,'Mamba-2 370M   /   P10 matched checkpoints   /   352 paired families per task   /   adverse history',16)
    label(143,121,'Answer margin',18,700)
    label(143,145,'Mean log probability gap per token',14)
    label(587,121,'Extra increase in error rate vs Full128',18,700)
    label(587,145,'Late minus early difference, percentage points',14)
    x=lambda v:158+95*v
    u=lambda v:597+9.1*(v+15)
    for z in range(4):
        line(x(z),179,x(z),434,'#cbd5de')
        label(x(z),171,str(z),13,anchor='middle')
    for z in [-15,-10,-5,0,5,10,15,20,25]:
        line(u(z),179,u(z),434,'#778c9b' if not z else '#dae1e7',2 if not z else 1)
        label(u(z),171,str(z),13,anchor='middle')
    colors=['#536577','#007b80','#b34821']
    for i,t in enumerate(('color','number','relation')):
        y=214+91*i
        label(34,y+5,t.capitalize(),16,700)
        for j,k in enumerate(('Pfull','Pnative','Pbass')):
            r=data['scores'][k][t]
            h=y+(j-1)*21
            c=colors[j]
            a,b=x(r['early'][0]),x(r['late'][0])
            line(a,h,b,h,c,3)
            point(a,h,c,True)
            point(b,h,c)
            if j:
                mean,lo,hi=[z*100 for z in data['differences'][k][t]['all']['effect']]
                line(u(lo),h,u(hi),h,c,3)
                point(u(mean),h,c)
                label(1045,h+5,f'{mean:+.1f}',14,700,'end',c)
    for i,k in enumerate(('Full128','Native64','BASS64')):
        h=35+i*131
        line(h,467,h+20,467,colors[i],4)
        label(h+28,472,k,15,600)
    point(463,467,'#536577',True)
    label(478,472,'Early rival',14)
    point(588,467,'#536577')
    label(603,472,'Late rival',14)
    label(34,509,'Family bootstrap intervals use 98.33% for Native64 and descriptive 95% for BASS64.',14)
    label(34,533,'Unconditional effects only. The calibrated match retained 0, 0 and 23 families respectively.',14,600)
    return '\n'.join(parts+['</g></svg>',''])


if __name__=='__main__':
    d=Path('research/phase14/evidence')
    (d/'comparison.svg').write_text(chart(json.loads((d/'margins.json').read_text())))

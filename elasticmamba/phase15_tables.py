"""Rebuild tables, CSV and SVG solely from deidentified evidence in the checkout."""
from pathlib import Path
import csv,json

root=Path('research/phase15')
d=root/'evidence'
def read(name):return json.loads((d/(name+'.json')).read_text())
def table(head):return ['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']
def row(*a):return '|'+'|'.join(map(str,a))+'|'
def pct(x):return f'{x[0]*100:.2f}'
def iv(x,s=100):
    if x is None:return '无估计'
    return ('%.2f [%.2f, %.2f]' if s==100 else '%.3f [%.3f, %.3f]')%tuple(s*i for i in x)

labels=['Full128','Native64','BASS64']
models=['full','native','bass']
fields={'color':'颜色','number':'数字'}
def save(name,lines):
    (d/(name+'.md')).write_text('\n'.join(lines)+'\n')

def behavior():
    rates=table(['组','域','模型','内容 %','实体键 %','绑定 %','四问 %','四选 %','生成 %','BC'])
    delta=table(['组','域','布局','选择性差 pp [区间]','扣内容 pp','扣身份 pp','同名绑定 %','同名四问 %'])
    support=table(['组','域','布局','n 原始','n 半宽','n 严格','排除','n 双宽','全组差 pp','严格差 pp'])
    scales=table(['组','域','模型','T','A1 原始','A1 校准','ECE 前/后 %'])
    records=[]
    for group in 'LNP':
        a=read(group)
        for f,t in fields.items():
            for model,label in zip(models,labels):
                b=a[f]['base'][model]
                rates.append(row(group,t,label,*[pct(b[k]) for k in ('content','key','binding','all4','multi','exact')],round(b['bc'][0],3)))
                scales.append(row(group,t,label,round(a['T'][model],3),round(b['margins'][0],3),round(b['scaled'][0],3),
                                  '/'.join('%.2f'%(x*100) for x in b['ECE'])))
                for kind in ('base','same'):
                    for k in ('content','key','binding','all4','multi','exact','bc','select'):
                        records.append([group,f,model,kind,k,*a[f][kind][model][k]])
                if model=='full':continue
                v=a[f]['base'][model+'_vs_full']
                b=a[f]['same'][model]
                delta.append(row(group,t,label,iv(v['select']),*[iv(c) for c in v['per_control']],pct(b['binding']),pct(b['all4'])))
                q=a[f]['support'][model]
                support.append(row(group,t,label,q['raw']['n'],q['half']['n'],q['strict']['n'],q['strict']['excluded'],
                          q['wide']['n'],iv(q['all']),iv(q['strict']['excess'])))
    save('behavior',['# 分组行为结果','','L、N 为 680 步种子 11101 和 15101。P 为 2732 步 11101。每格 256 族，生成只用前 32 族。','']+rates+
        ['','## 相对同训 Full 的选择性代价','','L/N Native 的选择性差采用四比较校正区间。其他均为描述性 95% 区间。扣内容和扣身份分别是绑定降幅减对应单项降幅。','']+delta)
    save('support',['# 分差支持与校准','','同一 A1 的同名净错增量差。原始半径 .75，校准半宽/严格/双宽为 .375/.75/1.5。','']+support+
         ['','## 温度、平均分差和十箱 ECE','','ECE 按四个问题的二选一最大概率估计。','']+scales)
    with (d/'endpoints.csv').open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow(['group','field','model','condition','metric','estimate','lo','hi']);w.writerows(records)

def diagnostic():
    p=read('panel')
    table1=table(['配置','颜色内容 %','颜色绑定 %','颜色四问 %','数字内容 %','数字绑定 %','数字四问 %'])
    for name,b in p.items():
        table1.append(row(name,*[pct(b[f+'_base'][k]) for f in fields for k in ('content','binding','all4')]))
    save('ranks',['# 64 族容量筛查','','H 开头为 130M，其余 370M。B 开头为同训 96 组。post 为固定 BASS，native 为谱坐标，ghost 为 GHOST2 统计次序。','']+table1)
    a=read('extra')
    items=table(['任务','Full 单问/四问 %','Native 单问/四问 %','BASS 单问/四问 %'])
    for key in sorted(a['Pfull']):
        items.append(row(key,*[' / '.join(pct(a['P'+m][key][k]) for k in ('binding','all4')) for m in models]))
    save('secondary',['# 更新、关系和提示辅助诊断','','每域 64 个事实族。重复、首次、顺序题使用不同提示条件，不作为纯位置因果估计。','']+items)
    a=read('edit_effects')
    out=['# 分层与干预回执','','每一行每个模型 24 族 × 4 问。纠正与新错按题计，区间按族重采样。']
    for f in ['color','relation']:
        out+=['','## '+f,'']+table(['模型','干预','纠正','新错','共同错中纠正/同题 Full/总数','即时 BC 增量','额外增量 vs Full','再问 BC 增量'])
        for m in models:
            for k,(x,y) in a[f][m]['edits'].items():
                out.append(row(m,k,x['fixed'],x['lost'],f"{x['common_fixed']}/{x['common_full']}/{x['common']}",iv(x['delta'],1),iv(x['extra'],1),iv(y['delta'],1)))
    save('edits',out)

def plot():
    a=read('P')
    z=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 884 440" width="884" height="440">',
       '<rect width="884" height="440" fill="#f8fafc"/>','<g font-family="Arial,sans-serif" fill="#182b42">',
       '<text x="32" y="40" font-weight="bold" font-size="22">Access and association  /  370M · P10 · 2,732 steps</text>']
    colors=['#213955','#027968','#b64328']
    for i,(m,c) in enumerate(zip(labels,colors)):
        x=34+148*i
        z.append(f'<circle cx="{x}" cy="69" r="5" fill="{c}"/><text x="{x+12}" y="74" font-size="15">{m}</text>')
    for col,(f,title) in enumerate(zip(fields,['Color','Number'])):
        x=35+430*col
        z.append(f'<text x="{x}" y="110" font-weight="bold">{title}</text>')
        for i,(k,name) in enumerate(zip(['content','key','binding','all4'],['Value','Key','One query','All four'])):
            y=152+68*i
            z.append(f'<text x="{x}" y="{y+4}" font-size="14">{name}</text>')
            for j,(m,c) in enumerate(zip(models,colors)):
                mu,l,h=a[f]['base'][m][k];b=x+88;v=y+17*(j-1)
                z.append(f'<path d="M{b+l*224:.1f},{v} H{b+h*224:.1f}" stroke="{c}" stroke-width="3"/><circle cx="{b+mu*224:.1f}" cy="{v}" r="4" fill="{c}"/><text x="{b+237}" y="{v+5}" font-size="14" fill="{c}">{mu*100:.1f}%</text>')
        for t in (0,.5,1):
            r=x+88+224*t
            z.append(f'<path d="M{r},124 V383" stroke="#445d74" opacity=".17"/><text x="{r}" y="400" text-anchor="middle" font-size="12">{t*100:.0f}%</text>')
    z.append('<text x="32" y="427" font-size="13">256 paired families per domain · 95% descriptive family bootstrap intervals · All four requires every answer correct</text></g></svg>')
    (d/'binding.svg').write_text('\n'.join(z)+'\n')

if __name__=='__main__':
    behavior();diagnostic();plot()

"""Regenerate the vector figures from the existing listener tables, with pdflatex."""
from pathlib import Path
from statistics import mean
import csv, math, subprocess
from math import log
out=Path(__file__).parent.resolve()
versions=('original','refit')
def data(name):
    with (out/'data'/f'{name}.csv').open() as fp:
        return list(csv.DictReader(fp))
people=data('listeners')
ci=data('intervals')
def row(rows,ver,name):
    r,=[r for r in rows if r['version']==ver and r['measure']==name]
    return r
def triples(r):
    return [float(r[k]) for k in ('mean','lower','upper')]
def vals(ver,m):
    rows=sorted([r for r in people if r['version']==ver],key=lambda r:int(r['listener']))
    assert [int(r['listener']) for r in rows]==list(range(1,17))
    arr=[float(r['rate8'])-float(r['rate16']) if m=='rate8_minus_rate16' else float(r[m]) for r in rows]
    assert abs(mean(arr)-triples(row(ci,ver,m))[0])<1e-7
    return arr
def pt(x,y):
    return f'({x:.4f},{y:.4f})'
def init(h,w=514):
    global a,add
    a=[]
    add=a.append
    add(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,newtxtext,newtxmath,tikz}
\usetikzlibrary{arrows.meta}
\definecolor{blue}{HTML}{174F75}
\definecolor{ink}{HTML}{15191D}
\definecolor{mid}{HTML}{646B70}
\definecolor{light}{HTML}{B1B6BA}
\begin{document}
\fontsize{9}{10.5}\selectfont
\begin{tikzpicture}[x=1pt,y=-1pt,inner sep=0pt,outer sep=0pt,line width=.47pt,draw=ink,text=ink,
 line join=round,>=Stealth]
""")
    add(r'\path[use as bounding box] (0,0) rectangle '+pt(w,h)+';')
def txt(x,y,s,anchor='center',sz=9,style=''):
    add(r'\node[anchor='+anchor+','+style+'] at '+pt(x,y)+r'{\fontsize{'+str(sz)+'}{'+str(round(sz+1.2,2))+r'}\selectfont '+s+'};')
def path(coords,style=''):
    add(r'\draw['+style+'] '+' -- '.join(pt(*b) for b in coords)+';')
def line(x,y,X,Y,style=''):
    path([(x,y),(X,Y)],style)
def circle(x,y,r,style='fill=ink'):
    add(r'\draw['+style+'] '+pt(x,y)+' circle[radius='+str(r)+'pt];')
def nights():
    # the two sets of nights, in colours that no dataset uses
    add(r'\definecolor{early}{HTML}{D07A1F}\definecolor{late}{HTML}{8A3500}')
def panel(x,y,letter):
    txt(x,y,r'\textbf{('+letter+')}',"west",10)
def mark(x,y,j,size=2,ave=False):
    if not j:
        circle(x,y,size,'fill=blue,draw=blue,line width=.42pt')
    else:
        t=size*1.24
        path([(x,y-t),(x+t,y),(x,y+t),(x-t,y),(x,y-t)],'draw=ink,fill=white,line width=.72pt')
    if ave:
        line(x-1.8,y,x+1.8,y,'white' if not j else 'ink')
        line(x,y-1.8,x,y+1.8,'white' if not j else 'ink')
def finish(name):
    add(r'\end{tikzpicture}\end{document}')
    tex='fig'+str(name)+'.tex'
    (out/tex).write_text('\n'.join(a)+'\n')
    r=subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode',tex],cwd=out,stdout=subprocess.PIPE)
    if r.returncode: raise RuntimeError(r.stdout.decode(errors='replace')[-1200:])
    print('fig',name,'ready')
def fig1():
    """The problem (schematic, example scores), average against worst swap, and four ways to return."""
    from itertools import combinations
    init(164)
    # Preserve the nominal left-side cEEGrid projection. One site denotes a pair.
    positions=[(r['label'][9:].lstrip('0'),float(r['y']),float(r['z']))
               for r in data_tsv() if r['label'].startswith('ceegrid_L')]
    names=[n for n,_,_ in positions]
    assert names==['1','2','3','4','4a','4b','5','6','7','8']
    before=set(names)-{'1','8'}
    after=set(names)-{'2','6'}
    old,new=[set(combinations(sorted(m),4)) for m in (before,after)]
    assert len(old)==len(new)==70 and len(old & new)==15 and len(new-old)==55
    def ear(x,y):
        # Schematic left pinna. The outline is an orientation cue, not a measured contour.
        add(r'\begin{scope}[shift={'+pt(x,y)+r'},scale=0.8,draw=light,line cap=round,line join=round]')
        add(r"""\draw[line width=.7pt]
 (-14,-8) .. controls (-18,-14) and (-15,-24) .. (-6,-27)
 .. controls (4,-31) and (16,-27) .. (17,-15)
 .. controls (19,-4) and (14,5) .. (9,11)
 .. controls (5,16) and (6,22) .. (1,26)
 .. controls (-4,30) and (-12,27) .. (-11,20)
 .. controls (-11,16) and (-8,15) .. (-11,10);
\draw[line width=.55pt]
 (-12,-10) .. controls (-16,-18) and (-9,-25) .. (0,-24)
 .. controls (10,-24) and (15,-17) .. (13,-9)
 .. controls (12,-3) and (10,0) .. (8,3);
\draw[line width=.55pt]
 (-9,-19) .. controls (-7,-14) and (2,-13) .. (5,-6)
 .. controls (9,3) and (4,10) .. (-2,13);
\draw[line width=.65pt]
 (-15,-9) .. controls (-11,-11) and (-6,-8) .. (-5,-6)
 .. controls (1,-6) and (4,0) .. (0,5)
 .. controls (-3,8) and (-5,8) .. (-5,12)
 .. controls (-6,15) and (-9,14) .. (-10,12);
\end{scope}""")
    def cross(x,y,r,style):
        line(x-r,y-r,x+r,y+r,style); line(x-r,y+r,x+r,y-r,style)
    def contact(x,y,kind):
        if kind=='use':circle(x,y,2.7,'draw=ink,fill=white,line width=.8pt')
        elif kind=='new':circle(x,y,3.5,'draw=blue,fill=blue,line width=.5pt')
        elif kind=='fail':circle(x,y,3.5,'draw=ink,fill=white,line width=.8pt'); cross(x,y,2.4,'ink,line width=.9pt')
        elif kind=='spare':circle(x,y,1.5,'draw=mid,fill=mid,line width=.35pt')
        else:cross(x,y,1.9,'mid,line width=.75pt')
    def box(x,y,X,Y,style):
        add(r'\draw['+style+'] '+pt(x,y)+' rectangle '+pt(X,Y)+';')
    grey,open_,full=('draw=mid,fill=light,line width=.5pt','draw=ink,fill=white,line width=.5pt','draw=blue,fill=blue,line width=.5pt')
    # (a) One EEG window, two layouts, two choices.
    panel(1,8,'a')
    txt(118,8,'Same EEG, other contacts, another choice',sz=9.9)
    for ox,layout,title in [(50,before,r'Before ($M$)'),(182,after,r'After ($N$)')]:
        oy=68
        txt(ox,21,title,sz=9.2)
        ear(ox,oy)
        coords=[(ox-82*y,oy-80*z) for _,y,z in positions]
        path(coords,'line width=.5pt,light')
        for (n,y,z),(x,Y) in zip(positions,coords):
            if n in layout: kind='fail' if n not in after else 'new' if n not in before else 'use'
            else: kind='spare' if layout is before else 'gone'
            contact(x,Y,kind)
            txt(x-9.2*y/.34,Y-8.4*z/.34,r'\textbf{'+n+'}' if kind in ('fail','new') else n,sz=8.3,
                style={'new':'text=blue','spare':'text=mid','gone':'text=mid'}.get(kind,'text=ink'))
    line(98,68,134,68,'->,line width=.8pt')
    txt(116,59.5,r'\strut 2, 6 fail',sz=8.5)
    txt(116,77,r'\strut 1, 8 take over',sz=8.5)
    # Example totals. Grey: the 15 shared subsets, equally long in both layouts. The rest: the other 55.
    txt(116,105.5,r'\strut Total scores (example)',sz=8.4,style='text=mid')
    shared={'Attended':11,'Ignored':9}
    for x,rest,style in [(4,{'Attended':41,'Ignored':34},open_),(136,{'Attended':33,'Ignored':43},full)]:
        best=max(shared,key=lambda k:shared[k]+rest[k])
        for y,k in ((117,'Attended'),(128,'Ignored')):
            txt(x,y,r'\strut '+(r'\textbf{'+k+'}' if k==best else k),'west',8.5)
            box(x+38,y-3.4,x+38+shared[k],y+3.4,grey)
            box(x+38+shared[k],y-3.4,x+38+shared[k]+rest[k],y+3.4,style)
        txt(x,141,r'\strut Choice: \textbf{'+best.lower()+' talker}','west',8.8,'text=blue' if style==full else 'text=ink')
    box(4,153,10,159,grey); txt(13.5,156,r'\strut 15 subsets in both: same scores','west',8.4)
    box(136,153,142,159,open_); box(142,153,148,159,full); txt(151.5,156,r'\strut other 55: replaced','west',8.4)
    # (b) Exact values from Supplementary Section S10.5: only single positions contribute, two candidates with equal means.
    same=mean(min(m)==min(n) for m in combinations(range(10),8) for n in combinations(range(10),8) if len(set(m)-set(n))==2)
    equal=100*math.acos(.75)/math.pi; one=50*(1-same); assert abs(same-.6)<1e-12 and round(equal,1)==23.0 and round(one,1)==20.0
    panel(238,8,'b')
    txt(306,8,'The average can mislead',sz=9.9)
    txt(302,22,r'Changed choices (\%)',sz=9.2)
    base,unit=145,1.9
    for x,label,values in [(272,'Average swap',(equal,one)),(332,'Worst swap',(equal,50))]:
        for u,v,style in ((x-17,values[0],'draw=blue,fill=blue,line width=.7pt'),(x+1.5,values[1],'draw=ink,fill=white,line width=.7pt')):
            box(u,base,u+15.5,base-unit*v,style); txt(u+7.75,base-unit*v-5.5,f'{v:.0f}',sz=8.8)
        txt(x,base+9.5,label,sz=8.8)
    line(244,base,360,base,'line width=.57pt')
    for y,style,s in ((45,'draw=blue,fill=blue,line width=.7pt','Equal weights'),(57,'draw=ink,fill=white,line width=.7pt','One position only')):
        box(244,y-3,250,y+3,style); txt(253.5,y,r'\strut '+s,'west',8.6)
    # (c) A pair that fails and works again, under four rules. The rules differ only until another pair fails.
    panel(375,8,'c')
    txt(451,8,'When does a pair return?',sz=9.9)
    t=[376,392,436,492,513]
    for x,s in zip(t[1:4],('X fails','X works again','Y fails')):
        txt(x,22,r'\strut '+s,sz=8.4); line(x,27.5,x,147,'light,densely dashed,line width=.55pt')
    for y,name,how,h,late in ((45,'Immediate return','as soon as X works',3.4,0),(74,'Agreed return','once both layouts agree',3.4,17),
                              (103,'New arrivals half','at once, half weight',1.7,0),(132,'Waiting','when Y fails',0,0)):
        for u,v,g in ((t[0],t[1],3.4),(t[2]+late,t[3],h),(t[3],t[4],3.4)):
            if g: add(r'\fill[blue] '+pt(u,y+6-g)+' rectangle '+pt(v,y+6+g)+';')
        txt(375.2,y-5.5,r'\strut '+name+r': \textcolor{mid}{'+how+'}','west',8.6,'fill=white,inner sep=.8pt')
    add(r'\fill[blue] '+pt(376,153.5)+' rectangle '+pt(384,158.5)+';'); txt(387.5,156,r'\strut X in use (height: its weight)','west',8.4)
    finish(1)
def data_tsv():
    with (out/'data'/'template.tsv').open() as fp:
        return list(csv.DictReader(fp,delimiter='\t'))
def axes(x,y,w,h,xmin,xmax,ymin,ymax,xticks,yticks,xlab,ylab):
    X=lambda z: x+w*(z-xmin)/(xmax-xmin)
    Y=lambda z: y-h*(z-ymin)/(ymax-ymin)
    path([(x,y-h),(x,y),(x+w,y)],'line width=.57pt')
    for v in xticks:
        v,t=v if type(v)==tuple else (v,str(v))
        line(X(v),y,X(v),y+2.8)
        txt(X(v),y+9,'$'+t+'$',sz=8.5)
    for v in yticks:
        v,t=v if type(v)==tuple else (v,str(v))
        line(x-2.7,Y(v),x,Y(v))
        txt(x-5,Y(v),'$'+t+'$','east',8.5)
    txt(x+w/2,y+23,xlab,sz=9.3)
    txt(x-25,y-h/2,ylab,sz=9.3,style='rotate=90')
    return X,Y


def paths():
    """Fig. S1. Counting a correction, and the two listener comparisons."""
    init(264)
    # Illustrative subgraph in one window, independent of the listener points.
    panel(2,8,'a')
    for x,title in [(64,'Four starting layouts'),(193,r'One destination $N$'),
                    (316,'Overall accuracy'),(445,'Post-swap error')]:
        txt(x,8,r'\strut '+title,sz=9.65)
    txt(34,32,'Both methods',sz=9)
    txt(34,43,'correct',sz=9)
    for i in range(4):
        y=21.5+11*i
        txt(73,y,r'$M_'+str(i+1)+'$',sz=8.7)
        circle(85,y,2.45,'draw=ink,fill=white,line width=.7pt')
        line(89,y,128,38+.24*(y-38),'-{Stealth[length=3.3pt,width=2.4pt]},line width=.54pt')
    circle(135,38,5.5,'draw=blue,fill=blue')
    txt(135,38,r'$N$',sz=8.5,style='text=white')
    txt(148,31,'Joint decoding','west',8.8)
    txt(148,45,'Subset averaging','west',8.8)
    txt(245,31,'Wrong','east',8.8)
    txt(245,45,'Correct','east',8.8,style='text=blue')
    for x in [255,377]:
        line(x,18,x,56,'light,line width=.48pt')
    for x,how,outcome in [(316,'Count each decision once',r'\textbf{1 more correct decision}'),
                          (445,'Count each eligible swap once',r'\textbf{4 fewer post-swap errors}')]:
        txt(x,30,how,sz=8.75)
        txt(x,45,outcome,sz=9.35,style='text=blue')
    line(3,62,511,62,'light,line width=.48pt')
    # Common key. The plus sign distinguishes the two sample means.
    for j,(x,s) in enumerate(((44,'Original (640 trials)'),(148,'Refit (615 trials)'))):
        mark(x,73,j,2.1)
        txt(x+7,73,s,'west',9)
        mark(244+14*j,73,j,3.35,True)
    txt(266,73,'Mean across listeners','west',9)
    line(369,73,389,73,'mid,dashed,line width=.68pt')
    txt(396,73,'Equal improvement','west',9)
    # Both axes use percentage points. The two comparisons have different ranges.
    for k,(field,title,xl,xh,yl,yh,xt,yt) in enumerate([
            ('equal','Subset averaging vs. joint decoding',-3,7,-3,14,[-2,0,2,4,6],[-2,0,2,4,6,8,10,12,14]),
            ('first','First-order vs. equal weighting',-1.2,2.6,-1,3.6,[-1,0,1,2],[-1,0,1,2,3])]):
        x0=3+k*257
        panel(x0,89,'bc'[k])
        txt(x0+138,89,r'\strut '+title,sz=9.75)
        X,Y=axes(x0+32,234,211,120,xl,xh,yl,yh,xt,yt,
                 r'Accuracy gain (pp)',r'Post-swap error reduction (pp)')
        line(X(xl),Y(0),X(xh),Y(0),'light,line width=.4pt')
        line(X(0),Y(yl),X(0),Y(yh),'light,line width=.4pt')
        line(X(max(xl,yl)),Y(max(xl,yl)),X(min(xh,yh)),Y(min(xh,yh)),'mid,dashed,line width=.68pt')
        txt(x0+88,102,'Mean gap','east',8.9,style='text=mid')
        centers=[]
        for j,ver in enumerate(versions):
            xx,yy=[vals(ver,field+'_'+m) for m in ['accuracy_gain','error_reduction']]
            for i,(x,y) in enumerate(zip(xx,yy),1):
                assert xl<x<xh and yl<y<yh
                mark(X(x),Y(y),j,2.05)
                if not j and not k and i==6:
                    txt(X(x)-27,Y(y),r'\textbf{06}',sz=9.2,style='text=blue')
                    line(X(x)-19,Y(y),X(x)-3.4,Y(y),'-{Stealth[length=3pt,width=2.5pt]},blue,line width=.54pt')
                if not j and not k and i in (8,13):
                    txt(X(x)+5,Y(y)-1,f'{i:02d}','west',8.25,style='text=mid')
            m,n=mean(xx),mean(yy)
            gap=mean(y-x for x,y in zip(xx,yy))
            assert math.isclose(n-m,gap,abs_tol=1e-10)
            assert round(gap,2)==[[2.62,2.50],[.39,.36]][k][j]
            label_x=x0+100+64*j
            mark(label_x,102,j,3.0,True)
            txt(label_x+7,102,f'+{gap:.2f} pp','west',9.1,
                style='text='+('blue','ink')[j])
            centers.append((m,n,j))
        for m,n,j in centers:
            style=('blue','ink')[j]+',line width=.67pt'
            line(X(m),Y(m),X(m),Y(n),style)
            mark(X(m),Y(n),j,3.45,True)
    finish('S1')


def shape(x,y,kind,colour,size=2.3,open_=False):
    """Circle, square or diamond. Open marks have a white fill."""
    st=('fill=white,draw='+colour+',line width=.78pt') if open_ else ('fill='+colour+',draw=white,line width=.35pt')
    if kind=='o': circle(x,y,size,st); return
    t=size*(1.3 if kind=='d' else .92)
    p=[(x,y-t),(x+t,y),(x,y+t),(x-t,y)] if kind=='d' else [(x-t,y-t),(x+t,y-t),(x+t,y+t),(x-t,y+t)]
    add(r'\draw['+st+'] '+' -- '.join(pt(*b) for b in p)+' -- cycle;')
def fig2():
    """(a) Other weights minus equal weights on the same subset scores, for the average swap and for the held-out worst swap of each person, below the rates under equal weights. (b) Learned minus equal weights in fifths of swaps ordered by the extra weight on the replaced contacts, with the slope that the model gives from equal-weight scores. (c) That slope for each person against the slope recorded with arbitrary position weights. Black ticks and lines are the model."""
    from statistics import stdev
    init(166); t={16:2.13145,15:2.14479,9:2.30600}; dashed='mid!76!white,densely dashed,line width=.5pt'
    sets=[('Four talkers','four-talker','original','o','blue'),('Motor imagery','motor imagery','all','s','mid'),('Two talkers','two-talker','own','d','ink')]
    def inter(z): m=mean(z); h=t[len(z)]*stdev(z)/len(z)**.5; return m-h,m,m+h
    for x,(name,d,v,m,c) in zip((5,88,174),sets): shape(x,7,m,c,2.45); txt(x+6,7,SAME+name,'west',8.7)
    line(252,3.6,252,10.4,'ink,line width=.9pt'); line(256,7,267,7,'ink,line width=.95pt'); txt(271,7,SAME+'Model','west',8.7)
    # (a) every rule against equal weights, one row per dataset
    panel(1,22,'a'); txt(128,22,'Random weights change more choices',sz=9.6); rows=data('worst_swaps'); model={(r['dataset'],r['version'],r['rule']):float(r['model']) for r in data('random_model')}
    unit=16; rules=(('random, by layout',('Random',)),('favoring some positions',('Random, favoring','positions')),('learned',('Learned',)))
    top=lambda g: 53.5+27.8*g
    txt(1,46.5,r'\strut Equal (\%)','west',8.7)
    for g,(_,label) in enumerate(rules):
        for i,s in enumerate(label): txt(1,top(g)+13.4+9.4*(i-(len(label)-1)/2),r'\strut '+s,'west',8.7)
        line(1,top(g)-.8,235,top(g)-.8,'light!60!white,line width=.4pt')
    for x0,lo,hi,f,title in ((72,-1.5,2,'changed','Average swap'),(139,-1.5,4.5,'cross_changed','Worst swap')):
        w=unit*(hi-lo); X=lambda z: x0+unit*(z-lo); txt(x0+w/2,35,title,sz=8.9); line(X(0),top(0),X(0),137,dashed); line(x0,137,x0+w,137,'line width=.57pt')
        for v in range(-1,int(hi)+1): line(X(v),137,X(v),139.8); txt(X(v),146,f'${v}$',sz=8.5)
        for j,(name,d,v,m,c) in enumerate(sets):
            val={(int(r['person']),r['rule']):float(r[f]) for r in rows if (r['dataset'],r['version'])==(d,v)}; who=sorted({p for p,_ in val}); u=x0+w/2+26*(j-1)-10.5
            shape(u,46.5,m,c,2.1); txt(u+4,46.5,r'\strut '+f"{mean(val[p,'equal'] for p in who):.1f}",'west',8.7)
            for g,(rule,_) in enumerate(rules):
                a_,b_,c_=inter([val[p,rule]-val[p,'equal'] for p in who]); assert lo<=a_ and c_<=hi; q=top(g)+6+7.4*j; line(X(a_),q,X(c_),q,c+',line width=.75pt')
                if f=='changed' and rule!='learned': z=model[d,v,rule]; line(X(z),q-3.5,X(z),q+3.5,'ink,line width=.9pt')
                shape(X(b_),q,m,c,2.3)
    txt(153,160,'More changed choices than equal weights (pp)',sz=9.3)
    # (b) the change follows the extra weight on the replaced contacts, one plot per dataset
    fifth=data('fifths'); slope=data('learned'); panel(241,22,'b'); txt(333,22,'Learned weights move the risk',sz=9.6); txt(246,90,'Learned minus equal (pp)',sz=9.3,style='rotate=90')
    Y=lambda z: 137-94*(z+3)/5.5
    for i,(name,d,v,m,c) in enumerate(sets):
        x0=267+46*i; X=lambda z: x0+40*(z+1.75)/3.5; k=mean(float(r['slope_expected']) for r in slope if (r['dataset'],r['version'])==(d,v))
        line(x0,137,x0+40,137,'line width=.57pt'); line(x0,Y(0),x0+40,Y(0),dashed); line(X(0),43,X(0),137,dashed)
        for z in (-1,0,1): line(X(z),137,X(z),139.8); txt(X(z),146,f'${z}$',sz=8.5)
        if not i:
            line(x0,43,x0,137,'line width=.57pt')
            for z in (-3,-2,-1,0,1,2): line(x0-2.7,Y(z),x0,Y(z)); txt(x0-5,Y(z),f'${z}$','east',8.5)
        line(X(-1.7),Y(-1.7*k),X(1.7),Y(1.7*k),'ink,line width=.95pt'); txt(x0+20,35,f'slope {k:.2f}',sz=8.6)
        for q in range(1,6): u=[r for r in fifth if (r['dataset'],r['version'],r['fifth'])==(d,v,str(q))]; a_,b_,c_=inter([float(r['change']) for r in u]); x=X(mean([float(r['x']) for r in u])); assert -3<=a_ and c_<=2.5; line(x,Y(a_),x,Y(c_),c+',line width=.75pt'); shape(x,Y(b_),m,c,2.3)
    txt(333,160,'Extra weight of replaced contacts (pp)',sz=9.3)
    # (c) the slope, person by person
    def corr(u,v): U,V=mean(u),mean(v); return sum((x-U)*(y-V) for x,y in zip(u,v))/(sum((x-U)**2 for x in u)*sum((y-V)**2 for y in v))**.5
    panel(406,22,'c'); txt(466,22,'Slope of each person',sz=9.6); X,Y=axes(436,137,70,94,0,1.5,0,1.5,[0,(.5,'0.5'),1,(1.5,'1.5')],[0,(.5,'0.5'),1,(1.5,'1.5')],'Model slope',''); txt(412,90,'Recorded slope',sz=9.3,style='rotate=90'); line(X(0),Y(0),X(1.5),Y(1.5),'ink,line width=.95pt')
    txt(420.5,35,r'\strut $r$','west',8.8)
    for i,(name,d,v,m,c) in enumerate(sets):
        q=[(float(r['slope_expected']),float(r['slope_arbitrary'])) for r in slope if (r['dataset'],r['version'])==(d,v)]
        for x,y in q: shape(X(x),Y(y),m,c,2.1)
        shape(434+27.5*i,35,m,c,2.1); txt(438+27.5*i,35,r'\strut '+f'{corr(*zip(*q)):.2f}','west',8.6)
    finish(2)

def fig3():
    """When uneven weights pay. (a)-(b) First swap from a known layout: difference from equal weights in the rate of changed choices and in accuracy after the swap, against the weight of a spare; lines are the model from equal-weight scores, markers are recorded means with 95% intervals. (c) Working pairs in 17 recorded nights. (d) The planned contrasts of the replay of these nights; ticks are the model."""
    from statistics import stdev
    from itertools import groupby
    init(136); t={16:2.13145,15:2.14479,9:2.30600}; rows=data('spares'); model=data('spares_model')
    sets=[('Four talkers','four-talker','original','o','blue'),('Motor imagery','motor imagery','all','s','mid'),('Two talkers','two-talker','own','d','ink')]
    rules={1.:'equal',.75:'spares x0.75',.5:'spares half',.25:'spares x0.25',0.:'spares ignored'}; at=lambda z:1-z
    for i,(name,d,v,m,c) in enumerate(sets): x=(5,88,174)[i]; shape(x,7,m,c,2.45); txt(x+6,7,name,'west',8.7)
    for (k,f,title,lo,hi,ticks) in (('a','changed','First swap: choices',*LIMITS['changed']),('b','after','First swap: accuracy',*LIMITS['after'])):
        x0=30 if k=='a' else 157; panel(x0-29,22,k); txt(x0+45,22,title,sz=9.3); X,Y=axes(x0,107,92,76,-.04,1.04,lo,hi,[(at(1.),'1'),(at(.75),'0.75'),(at(.5),'0.5'),(at(.25),'0.25'),(at(0.),'0')],ticks,'Weight of a spare',''); line(X(-.04),Y(0),X(1.04),Y(0),'mid!76!white,densely dashed,line width=.5pt')
        if k=='a': txt(5,69,'Relative to equal (pp)',sz=9.3,style='rotate=90')
        for (name,d,v,m,c),dx in zip(sets,(-1.7,0,1.7)):
            curve=sorted((at(float(r['weight'])),float(r[f])) for r in model if r['dataset']==d); base=curve[0][1]; path([(X(q),Y(y-base)) for q,y in curve],c+',line width=.95pt'); val={(int(r['person']),r['rule']):float(r[f]) for r in rows if (r['dataset'],r['version'],r['situation'])==(d,v,'any start')}; who=sorted({p for p,_ in val})
            for z,rule in rules.items():
                if z==1: continue
                e=[val[p,rule]-val[p,'equal'] for p in who]; h=t[len(e)]*stdev(e)/len(e)**.5; assert lo<=mean(e)-h and mean(e)+h<=hi,(d,f,rule,mean(e),h); x=X(at(z))+dx; line(x,Y(mean(e)-h),x,Y(mean(e)+h),c+',line width=.6pt'); shape(x,Y(mean(e)),m,c,2.3)
    # (c) working pairs, one row per night, in blocks of ten minutes; a thin line where fewer than four pairs worked
    tint={4:'blue!20!white',5:'blue!38!white',6:'blue!58!white',7:'blue!79!white',8:'blue'}; fill=lambda x,y,X,Y,c: add(r'\fill['+c+'] '+pt(x,y)+' rectangle '+pt(X,Y)+';')
    txt(276,7,'Pairs','west',8.7); line(302,7,309,7,'mid,line width=.6pt'); txt(311.5,7,'$<$4','west',8.7)
    for i,(k,c) in enumerate(tint.items()): fill(331+21*i,3.7,338+21*i,10.3,c); txt(340.5+21*i,7,str(k)+('+' if k==8 else ''),'west',8.7)
    panel(262,22,'c'); txt(336,22,'Nights: working pairs',sz=9.3); X=lambda h: 283+104*h/12.6; N=[[int(r['pairs']) for r in g] for _,g in groupby(data('nights'),key=lambda r:r['night'])]; assert len(N)==17 and max(map(len,N))<=75
    for i,v in enumerate(N):
        y=31+76*(i+.5)/17; b=0
        for k,g in groupby(min(k,8) if k>=4 else 0 for k in v):
            n=len(list(g)); u,w=X(b/6),X((b+n)/6); b+=n
            if k: fill(u,y-1.9,w,y+1.9,tint[k])
            else: line(u,y,w,y,'mid,line width=.6pt')
    line(283,107,387,107,'line width=.57pt')
    for h in (0,4,8,12): line(X(h),107,X(h),109.8); txt(X(h),116,f'${h}$',sz=8.5)
    txt(335,130,'Hours',sz=9.3); txt(273,69,'17 nights',sz=9.3,style='rotate=90')
    # (d) planned contrasts of the replay
    panel(397,22,'d'); txt(462,22,'Nights: choices',sz=9.3); R={(r['contrast'],r['dataset']):r for r in data('replay') if (r['version'],r['outcome'])==('main','changed')}; lo,hi=-2.75,.25; X=lambda v: 410+100*(v-lo)/(hi-lo); line(410,107,510,107,'line width=.57pt'); line(X(0),31,X(0),107,'mid!76!white,densely dashed,line width=.5pt'); txt(460,130,'Difference (pp)',sz=9.3); [(line(X(v),107,X(v),109.8),txt(X(v),116,f'${v}$',sz=8.5)) for v in (-2,-1,0)]
    for i,(c,title) in enumerate((('spares - equal','Spares $-$ equal'),('newcomers - equal','New arrivals $-$ equal'),('newcomers - spares','New arrivals $-$ spares'))):
        y=34.2+25.4*i; txt(414,y,title,'west',8.7)
        for j,(name,d,v,m,col) in enumerate(sets): r={k:float(R[c,d][k]) for k in ('mean','low','high','model')}; q=y+7.2+5.6*j; assert lo<=r['low'] and r['high']<=hi; line(X(r['low']),q,X(r['high']),q,col+',line width=.75pt'); line(X(r['model']),q-3.1,X(r['model']),q+3.1,'ink,line width=.9pt'); shape(X(r['mean']),q,m,col,2.3)
    finish(3)
LIMITS=dict(changed=(-5.3,.4,[-5,-4,-3,-2,-1,0]),after=(-3.2,.4,[-3,-2,-1,0]))
SAME=r'\vphantom{Fy}'                            # the same height for every legend entry, so that baselines agree
CURVES=(('Fixed number','mid','line width=.95pt',False,('five','six','seven','eight')),('Wait','blue','line width=1.15pt',False,('wait','wait, five','wait, six','wait, seven','wait, eight')),('Fixed delay','blue','densely dashed,line width=.75pt',True,('wait 240 min','wait 120 min','wait 60 min','wait 30 min','wait 20 min')))
def curves(X,Y,value):
    """What to do with a contact that works again: one line per kind of rule. value(rule) gives accuracy minus that of taking contacts back at once, and changed choices per night."""
    for name,c,style,open_,rules in CURVES:
        q=[value(r) for r in rules]; path([(X(u),Y(v)) for u,v in q],c+','+style)
        for u,v in q: circle(X(u),Y(v),1.75,('fill=white,draw='+c+',line width=.7pt') if open_ else 'fill='+c+',draw=white,line width=.3pt')
    u,v=value('all'); assert u==0; circle(X(u),Y(v),2.1,'fill=ink,draw=white,line width=.3pt')
def sample(x,y,k):
    name,c,style,open_,_=CURVES[k]; line(x,y,x+13,y,c+','+style); circle(x+6.5,y,1.75,('fill=white,draw='+c+',line width=.7pt') if open_ else 'fill='+c+',draw=white,line width=.3pt'); txt(x+17,y,SAME+name,'west',8.7)
def nightly(dataset,scores='first scores'):
    r={q['rule']:q for q in data('waiting') if (q['scores'],q['dataset'],q['weights'])==(scores,dataset,'equal')}; return lambda rule: (float(r[rule]['accuracy'])-float(r['all']['accuracy']),float(r[rule]['changed']))
def share(name,key,setting):
    """Mean of the two attention datasets for one set of nights: accuracy minus that of taking contacts back at once, and changed choices in percent of those when they are taken back at once."""
    r={(q['dataset'],q['rule']):q for q in data(name) if (q[key],q['weights'])==(setting,'equal')}; get=lambda rule,f: mean(float(r[d,rule][f]) for d in ('four-talker','two-talker'))
    return lambda rule: (get(rule,'accuracy')-get('all','accuracy'),100*get(rule,'changed')/get('all','changed'))
def fig4():
    """(a) What to do with a contact that works again, when the failures of 17 and of 79 nights are replayed. (b) Post-swap error of equal weights in 40 designs, model against recorded. (c, d) What an agreed return saves when the output follows the decoder only after a run of equal choices (filled) or the scores are averaged over time (open)."""
    init(242,252); nights(); kinds=[('four-talker','o','blue','Four talkers'),('motor imagery','s','mid','Motor imagery'),('two-talker','d','ink','Two talkers')]
    # (a) mean of the two attention datasets (Figs. S5 and S6 show every dataset)
    panel(1,7,'a'); txt(78,7,'Contacts that work again',sz=9.3); X,Y=axes(30,103,98,85,-.6,.03,0,112,[(-.5,'-0.5'),(-.25,'-0.25'),0],[0,50,100],'Accuracy change (pp)',''); txt(5,60,r'Changed choices (\%)',sz=9.3,style='rotate=90')
    for name,key,setting,c in (('waiting','scores','first scores','early'),('homes','setting','pairs','late')):
        v=share(name,key,setting); at=lambda rule: (X(v(rule)[0]),Y(v(rule)[1])); assert abs(v('all')[1]-100)<1e-9 and v('all')[0]==0
        path([at(r) for r in ('wait','wait, five','all')],c+',line width=1.05pt'); path([at(f'wait {k} min') for k in (240,120,60,30,20)]+[at('all')],c+',densely dashed,line width=.65pt')
        for k in (240,120,60,30,20): circle(*at(f'wait {k} min'),1.55,'fill=white,draw='+c+',line width=.65pt')
        for r in ('wait','wait, five'): shape(*at(r),'o',c,2.1)
        shape(*at('five'),'s',c,2.3); r,=[q for q in data('agreed') if (q['nights'],q['analysis'],q['dataset'])==(name=='waiting' and '17' or '79','first','attention')]; shape(X(-float(r['cost'])),Y(100-float(r['agreed'])),'d',c,2.3)
        if name=='waiting': txt(at('five')[0]+3,at('five')[1]-7.5,'Five in use',sz=8.7)
        x,y=at('wait'); txt(x+(-5 if name=='waiting' else 6),y+(-3.5 if name=='waiting' else 3),SAME+{'waiting':'17 nights','homes':'79 nights'}[name],'east' if name=='waiting' else 'west',8.7)
    circle(X(0),Y(100),2.1,'fill=ink,draw=white,line width=.3pt'); txt(X(0)-6,Y(100)-5.5,'Immediate return','east',8.7); txt(X(.025),Y(34),'Agreed','east',8.7); txt(X(.025),Y(25.5),'return','east',8.7)
    # (b) the model from one half of the windows, the recorded error in the other half
    md=data('model_designs'); panel(134,7,'b'); txt(207,7,'Post-swap error',sz=9.3); X,Y=axes(164,103,86,85,0,50,0,50,[0,20,40],[0,20,40],'Model (\\%)',''); txt(142,60,r'Recorded (\%)',sz=9.3,style='rotate=90'); line(X(0),Y(0),X(50),Y(50),'mid!76!white,line width=.7pt'); n=0
    for i,(d,m,c,l) in enumerate(kinds):
        v={'four-talker':'original','motor imagery':'all','two-talker':'own'}[d]; q=[r for r in md if (r['dataset'],r['version'])==(d,v)]; shape(170,22.5+10.3*i,m,c,2.3); txt(175.5,22.5+10.3*i,SAME+l,'west',8.7)
        for k in sorted({(r['positions'],r['replaced']) for r in q}):
            u=[r for r in q if (r['positions'],r['replaced'])==k]; shape(X(mean(float(r['error_held_model']) for r in u)),Y(mean(float(r['error_held']) for r in u)),m,c,2.1); n+=1
    assert n==40; txt(X(34),Y(6),'40 designs','center',8.7)
    # (c, d) switches of the output saved per night by an agreed return, by the run of equal choices that the output waits for
    s=data('smoothing'); z=data('averaging')                             # filled: a run of equal choices; open: scores averaged with this time constant, 79 nights
    for letter,left,d,v,title,runs,label in (('c',30,'two-talker','own','Two talkers',(1,2,4,8,15,30,60),{1:'1',4:'4',15:'15',60:'60'}),('d',164,'motor imagery','all','Motor imagery',(1,2,3,5,10),{1:'0.1',2:'0.2',5:'0.5',10:'1'})):
        width=86 if letter=='d' else 88; top=log(runs[-1]); panel(left-29 if letter=='c' else left-30,137,letter); txt(left+width/2,137,title,sz=9.3); X,Y=axes(left,213,width,65,-.12*top,1.06*top,-.05,.45,[(log(k),q) for k,q in label.items()],[0,(.2,'0.2'),(.4,'0.4')],'Run or time constant (s)',''); line(X(-.12*top),Y(0),X(1.06*top),Y(0),'mid!76!white,line width=.5pt')
        for w,c,shift in (('17','early',-1.7),('79','late',1.7)):
            q={int(r['run']):[-float(r[k]) for k in ('saved','saved_low','saved_high')] for r in s if (r['nights'],r['dataset'],r['version'])==(w,d,v)}; assert tuple(sorted(q))==runs
            path([(X(log(k))+shift,Y(q[k][0])) for k in runs],c+',line width=.95pt')
            for k in runs: line(X(log(k))+shift,Y(q[k][1]),X(log(k))+shift,Y(q[k][2]),c+',line width=.6pt'); shape(X(log(k))+shift,Y(q[k][0]),'o',c,1.9)
        q={round(float(r['constant'])/(1 if letter=='c' else .1),6):[-float(r[k]) for k in ('saved','saved_low','saved_high')] for r in z if (r['nights'],r['dataset'],r['version'])==('79',d,v) and float(r['constant'])>0}; path([(X(log(k)),Y(q[k][0])) for k in sorted(q)],'late,densely dashed,line width=.65pt')
        for k in q: line(X(log(k)),Y(q[k][1]),X(log(k)),Y(q[k][2]),'late,line width=.4pt'); circle(X(log(k)),Y(q[k][0]),1.55,'fill=white,draw=late,line width=.65pt')
        if letter=='d': circle(X(log(1.4)),Y(.385),1.55,'fill=white,draw=late,line width=.65pt'); txt(X(log(1.4))+5,Y(.385),SAME+'Averaged scores','west',8.7)
        first={(w,): min(k for k in runs if all(float(r['saved_high'])>=0 for r in s if (r['nights'],r['dataset'],r['version'])==(w,d,v) and int(r['run'])>=k)) for w in ('17','79')}; k,=set(first.values()); line(X(log(k)),Y(.035),X(log(k)),Y(.13),'mid,densely dotted,line width=.7pt'); txt(X(log(k)),Y(.235),'None detected','center',8.7); txt(X(log(k)),Y(.165),'(runs '+r'$\geq$'+'%g'%(k*(1 if letter=='c' else .1))+' s)','center',8.7)
        if letter=='c': txt(5,180.5,'Avoided per night',sz=9.3,style='rotate=90'); txt(X(log(4)),Y(.385),SAME+'17 nights','west',8.7); circle(X(log(4))-6,Y(.385),1.9,'fill=early,draw=white,line width=.35pt'); txt(X(log(4)),Y(.315),SAME+'79 nights','west',8.7); circle(X(log(4))-6,Y(.315),1.9,'fill=late,draw=white,line width=.35pt')
    finish(4)

def waiting():
    """Fig. S5. (a)-(c) The rules in the 17 earlier nights, for each dataset. (d) How much each rule saves against taking every contact back at once, model against recorded."""
    init(176); sets=[('Four talkers','four-talker','o','blue',1.75,[0,(.5,'0.5'),1,(1.5,'1.5')]),('Two talkers','two-talker','d','ink',.95,[0,(.3,'0.3'),(.6,'0.6'),(.9,'0.9')]),('Motor imagery','motor imagery','s','mid',1.55,[0,(.5,'0.5'),1,(1.5,'1.5')])]
    for k,x in enumerate((30,120,170)): sample(x,7,k)
    circle(252,7,2.1,'fill=ink,draw=white,line width=.3pt'); txt(258,7,SAME+'Immediate return','west',8.7)
    for i,(name,d,m,c,top,ticks) in enumerate(sets):
        x0=30+123*i; panel(x0-29,24,'abc'[i]); txt(x0+46,24,name,sz=9.6); X,Y=axes(x0,146,92,110,-1.12,.06,0,top,[(-1,'-1'),(-.5,'-0.5'),0],ticks,'Accuracy change (pp)',''); value=nightly(d); curves(X,Y,value)
        if not i: txt(5,91,'Changed choices per night',sz=9.3,style='rotate=90')
    panel(373,24,'d'); txt(456,24,'Saved by each rule',sz=9.6); X,Y=axes(408,146,96,110,0,60,0,60,[0,20,40,60],[0,20,40,60],r'Model (\%)',''); txt(385,91,r'Recorded (\%)',sz=9.3,style='rotate=90'); line(X(0),Y(0),X(60),Y(60),'mid!76!white,line width=.7pt'); n=0
    for i,(name,d,m,c,*_) in enumerate(sets):
        shape(414,42+10.3*i,m,c,2.3); txt(419.5,42+10.3*i,SAME+name,'west',8.7)
        for r in data('waiting'):
            if (r['scores'],r['dataset'],r['weights'])==('first scores',d,'equal') and r['rule']!='all': u,v=-float(r['model_saved']),-float(r['saved']); assert -1e-9<=u<=60 and -1e-9<=v<=60; shape(X(u),Y(v),m,c,2.1); n+=1
    assert n==42; txt(X(43),Y(5),'14 rules each','center',8.7)
    finish('S5')

def homes():
    """Fig. S6. The fifth test, on nights of 20 other people. (a) Share of the time with a given number of working pairs, for the two parts of the new nights. (b)-(d) The three rules in the new nights and in the earlier ones; vertical ticks are the model."""
    init(178); nights(); C=data('homes_contrasts'); P=data('homes_pairs'); find=lambda rows,**k: [r for r in rows if all(r[q]==v for q,v in k.items())]; fill=lambda x,y,X,Y,c: add(r'\fill['+c+'] '+pt(x,y)+' rectangle '+pt(X,Y)+';')
    panel(1,24,'a'); txt(83,24,'Working pairs',sz=9.6); X,Y=axes(30,148,104,112,-.6,6.6,0,70,list(range(7)),[0,20,40,60],'Pairs (of six)',''); txt(5,92,r'Share of the time (\%)',sz=9.3,style='rotate=90')
    for j,(part,name,c) in enumerate((('laboratory','Set up by staff','late!38!white'),('own','Put in by the person','late'))):
        fill(35,41+10.3*j-3.1,41,41+10.3*j+3.1,c); txt(44.5,41+10.3*j,SAME+name,'west',8.7)
        for r in find(P,part=part): u=X(int(r['pairs']))+(-5.3 if not j else .3); m,l,h=(float(r[q]) for q in ('share','low','high')); assert h<=70; fill(u,Y(m),u+5,148,c); line(u+2.5,Y(l),u+2.5,Y(h),'ink,line width=.55pt')
    new=find(C,nights='new',setting='pairs'); old=find(data('waiting_contrasts'),scores='first scores'); third=[dict(r,dataset='attention' if r['dataset']=='both' else r['dataset']) for r in data('replay') if (r['version'],r['outcome'],r['contrast'])==('main','changed','newcomers - equal')]
    sets=(('four-talker','Four talkers'),('two-talker','Two talkers'),('attention','Mean of both'),('motor imagery','Motor imagery')); y0=(48,75,102,129)
    for (d,name),y in zip(sets,y0): txt(204,y,SAME+(r'\textbf{'+name+'}' if d=='attention' else name),'east',8.7)
    for k,title,x,A,B,lo,hi,ticks,lab in (('b','Waiting $-$ immediate',212,find(C,nights='earlier',setting='first scores',contrast='wait, equal - all, equal',outcome='saved'),find(new,contrast='wait, equal - all, equal',outcome='saved'),0,100,((0,'0'),(50,'-50'),(100,'-100')),r'Changed choices (\%)'),
            ('c','Waiting $-$ five',316,find(old,contrast='wait, equal - five, equal',outcome='changed'),find(new,contrast='wait, equal - five, equal',outcome='changed'),.05,-.55,((0,'0'),(-.25,'-0.25'),(-.5,'-0.5')),'Changed per night'),
            ('d','New arrivals $-$ equal',420,third,find(new,contrast='five, half - five, equal',outcome='per'),.3,-4,((0,'0'),(-2,'-2'),(-4,'-4')),'Changed choices (pp)')):
        w=92; U=lambda v: x+w*(hi-v)/(hi-lo) if k!='b' else x+w*(1-v/100); panel(x-8,24,k); txt(x+50,24,title,sz=9); line(x,148,x+w,148,'line width=.57pt'); txt(x+w/2,171,lab,sz=9.3)
        for v,t in ticks: line(U(v),148,U(v),150.8); txt(U(v),157,'$'+t+'$',sz=8.5)
        z=100-100*2**-.5 if k=='b' else 0; line(U(z),36,U(z),148,'mid!76!white,densely dashed,line width=.5pt')
        for (d,_),y in zip(sets,y0):
            for S,dy,c,open_ in ((A,-5,'early',True),(B,5,'late',False)):
                r,=[q for q in S if q['dataset']==d]; m,l,h,e=(float(r[q]) for q in ('mean','low','high','model')); assert min(lo,hi)<=l and h<=max(lo,hi),(k,d,l,h); line(U(l),y+dy,U(h),y+dy,c+',line width=.85pt'); line(U(e),y+dy-3.6,U(e),y+dy+3.6,'ink,line width=.9pt'); shape(U(m),y+dy,'d' if d=='attention' else 'o',c,2.3,open_)
    shape(216,7,'o','early',2.3,True); txt(222,7,SAME+'17 earlier nights','west',8.7); shape(312,7,'o','late',2.3); txt(318,7,SAME+'79 new nights','west',8.7); line(396,3.4,396,10.6,'ink,line width=.9pt'); txt(401,7,SAME+'Model','west',8.7)
    finish('S6')

def formula():
    """Fig. S2. The formula for changed choices and its error at each penalty."""
    init(188,410); rows=data('formula')
    curve={k:[(float(r['x']),float(r['y'])) for r in rows if r['kind']==f'curve{k}'] for k in (2,4)}
    kinds=[('four-talker','o','blue','Four talkers'),('motor imagery','s','mid','Motor imagery'),('two-talker','d','ink','Two talkers')]
    # (a) means over people of layout pairs binned by relative score change
    panel(1,8,'a'); txt(107,8,'Recorded choices follow the formula',sz=9.6)
    X,Y=axes(33,156,148,132,0,1.4,0,80,[0,.4,.8,1.2],[0,20,40,60,80],r'Relative score change $x$','')
    txt(6,90,r'Changed choices (\%)',sz=9.3,style='rotate=90')
    for k,c in ((4,'blue'),(2,'ink')): path([(X(p),Y(q)) for p,q in curve[k]],c+',line width=.95pt')
    for i,(n,m,c,l) in enumerate(kinds):
        for r in rows:
            if r['kind']==n: shape(X(float(r['x'])),Y(float(r['y'])),m,c,2.45)
        shape(41,28+11*i,m,c,2.45); txt(47,28+11*i,l,'west',8.7)
    txt(X(1.0),Y(62),r'$K=4$','east',8.9,'text=blue'); txt(X(1.03),Y(27),r'$K=2$','west',8.9)
    # (b) mean absolute error over the 24 two-talker designs
    panel(216,8,'b'); txt(326,8,'Error on the two-talker data',sz=9.6)
    lam=['LW','1e-04','1e-03','1e-02','1e-01','1e+00','1e+01','1e+02']
    X,Y=axes(250,156,152,132,-.5,7.5,0,2,[(0,r'\mathrm{LW}'),(1.15,'10^{-4}'),(3,'10^{-2}'),(5,'1'),(7,'10^{2}')],[0,(.5,'0.5'),1,(1.5,'1.5'),2],r'Regularization $\lambda$','')
    txt(222,90,'Mean absolute error (pp)',sz=9.3,style='rotate=90')
    line(X(-.5),Y(1.5),X(7.5),Y(1.5),'mid,densely dashed,line width=.64pt'); txt(X(-.3),Y(1.585),'Preset limit','west',8.7,'text=mid')
    for p,m,c in (('shared','o','mid'),('own','d','ink')):
        v={r['x']:float(r['y']) for r in rows if r['kind']=='error '+p}; assert set(v)==set(lam)
        path([(X(i),Y(v[k])) for i,k in enumerate(lam) if i],c+',line width=.8pt')
        for i,k in enumerate(lam): shape(X(i),Y(v[k]),m,c,2.45)
    txt(X(4.85),Y(1.12),'Separate','east',8.7); txt(X(4.85),Y(1.02),'preprocessing','east',8.7); txt(X(5.2),Y(.17),'Shared preprocessing','center',8.7,'text=mid')
    finish('S2')

def tuning():
    """Fig. S4. Averaging versus joint decoding in three data sets, before and after tuning the joint decoder."""
    init(214)
    rows=data('tuning')
    groups=[('Four talkers','four-talker',(('original','All trials'),('refit','Flat trials excluded'))),
            ('Motor imagery','motor imagery',(('all','All trials'),('clean','Artifact trials excluded'))),
            ('Two talkers','two-talker',(('own','Separate preprocessing'),('shared','Shared preprocessing')))]
    def grey(lo,hi,x,y):
        line(lo,y,hi,y,'mid!70!white,line width=.8pt'); [line(t,y-1.9,t,y+1.9,'mid!70!white,line width=.8pt') for t in (lo,hi)]; circle(x,y,2.2,'fill=white,draw=mid,line width=.8pt')
    def blue(lo,hi,x,y):
        line(lo,y,hi,y,'blue,line width=.95pt'); [line(t,y-2.2,t,y+2.2,'blue,line width=.95pt') for t in (lo,hi)]; circle(x,y,2.35,'fill=blue,draw=blue')
    grey(156,170,163,8); txt(175,8,'Joint decoder not tuned','west',9.2); blue(286,300,293,8); txt(305,8,'Joint decoder tuned','west',9.2)
    for k,(meas,title,note,x0,w,lo,hi,ticks) in enumerate((('error','Post-swap error','Joint minus averaging (pp)',118,160,-3,15,[-3,0,3,6,9,12,15]),('accuracy','Accuracy','Averaging minus joint (pp)',362,148,-6,6,[-6,-3,0,3,6]))):
        X=lambda z:x0+w*(z-lo)/(hi-lo)
        panel(x0-(4 if k else 116),25,'ab'[k]); txt(x0+w/2,25,title,sz=9.75)
        line(X(0),34,X(0),184,'mid!76!white,densely dashed,line width=.5pt'); path([(x0,184),(x0+w,184)],'line width=.57pt')
        for v in ticks: line(X(v),184,X(v),186.8); txt(X(v),193,f'${v}$',sz=8.5)
        txt(x0+w/2,206,note,sz=9.3)
        for g,(name,d,V) in enumerate(groups):
            y=41+49*g
            if not k: txt(1,y,r'\textbf{'+name+'}','west',9.2)
            if g: line(1 if not k else x0,y-8.5,x0+w+(74 if not k else 0),y-8.5,'light!60!white,line width=.4pt')
            for i,(v,l) in enumerate(V):
                yy=y+13+13.5*i
                if not k: txt(8,yy,l,'west',8.8)
                for stage,fn,dy in (('untuned',grey,-2.6),('joint tuned',blue,2.6)):
                    r,=[r for r in rows if (r['dataset'],r['version'],r['stage'],r['measure'])==(d,v,stage,meas)]; m,a,b=triples(r); assert lo<=a<=m<=b<=hi,(d,v,stage,a,b); fn(X(a),X(b),X(m),yy+dy)
                    if stage=='joint tuned' and not k: txt(x0+w+6,yy,rf'\textbf{{{m:.2f}}} $[{a:.2f},{b:.2f}]$','west',8.6,'text=blue')
    finish('S4')

def ridge():
    """Fig. S3. Changed choices and accuracy at every fixed penalty."""
    init(250)
    rows=data('ridge')
    sets=[('four-talker','Four talkers'),('motor imagery','Motor imagery'),('two-talker','Two talkers')]
    lims={(d,'changed'):(0,45,[0,15,30,45]) for d,_ in sets}|{('four-talker','accuracy'):(30,45,[30,35,40,45]),('motor imagery','accuracy'):(50,70,[50,60,70]),('two-talker','accuracy'):(50,65,[50,55,60,65])}
    line(170,7,186,7,'blue,line width=1.1pt'); txt(191,7,'Joint decoding','west',9.2); line(280,7,296,7,'ink,densely dashed,line width=1.1pt'); txt(301,7,'Subset averaging','west',9.2)
    for j,(d,l) in enumerate(sets):
        for i,(f,yl) in enumerate((('changed',r'Changed choices (\%)'),('accuracy',r'Accuracy (\%)'))):
            x0=34+171*j; y0=112+107*i; lo,hi,t=lims[d,f]; e=[(-6,'10^{-6}'),(-3,'10^{-3}'),(0,'1'),(3,'10^{3}')]
            X,Y=axes(x0,y0,128,76,-6.2,3.2,lo,hi,e,t,r'Regularization $\lambda$' if i else '',yl)
            if not i: txt(x0+64,26,l,sz=9.75); panel(x0-32,26,'abc'[j])
            for m,st in (('joint','blue,line width=1.1pt'),('mean','ink,densely dashed,line width=1.1pt')):
                q=sorted((math.log10(float(r['ridge'])),float(r[f])) for r in rows if r['dataset']==d and r['method']==m); assert all(lo<=b<=hi for _,b in q),(d,f,m,min(b for _,b in q),max(b for _,b in q)); path([(X(p),Y(b)) for p,b in q],st)
    finish('S3')

if __name__=='__main__':
    import sys
    every=dict(fig1=fig1,fig2=fig2,fig3=fig3,fig4=fig4,S1=paths,S2=formula,S3=ridge,S4=tuning,S5=waiting,S6=homes)
    for name in sys.argv[1:] or every: every[name]()

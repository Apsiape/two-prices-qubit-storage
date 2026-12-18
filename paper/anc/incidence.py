"""Check every local incidence, parity, weight and translation overlap. Standard library."""
from itertools import combinations, product
from pathlib import Path
from fractions import Fraction as R
import json
import math
import sys


def validate(data,d):
    axes='123456'[:d]
    assert set(data)=={'dimension','A','slots','checks','bonds','factors'}
    assert data['dimension']==d and data['A']==10**6
    assert set(data['bonds'])==set(axes)
    for i in axes:
        assert data['bonds'][i]==[int(a!=b) for a,b in product('+-',repeat=2)]
    assert data['factors']==[[[t,1-t if good else -1] for good in (0,1)] for t in (0,1)]
    required={'selector','v','s'}
    rules=[('P0','v','12',1,0),('P1','s','12',1,2)]
    if d==6:
        rules.extend([('Z0','c',axes,4,3),('Z1','f',axes,4,5),
                      ('X0','c',axes,2,3),('X1','e',axes,2,1)])
    expected={}
    rows={}
    for name,tag,space,n,m in rules:
        for c in combinations(space,n):
            # Test incidence by all choices of a row and its displacement.
            support=[]
            for r in combinations(space,m):
                row=tag+(''.join(r) if space!='12' else '')
                required.add(row)
                diff=set(c)^set(r)
                if len(diff)!=1:
                    continue
                axis=int(diff.pop())
                for delta in range(-d,d+1):
                    if delta==0 or delta==axis*(n-m):
                        support.append([row,delta])
            key=name+'.'+''.join(c)
            expected[key]=['-' if name[0]=='P' else '+','X' if name=='X0' else 'Z',sorted(support)]
            c0=data['checks'][key]
            assert c0==expected[key],key
            for slot,delta in support:
                rows.setdefault((name,slot),set()).add(delta)
            # Every bit assignment on this check, both selectors.
            for bits in product((0,1),repeat=len(support)):
                parity=1
                for bit in bits:
                    parity*=(-1)**bit
                for b in '+-':
                    t=int(b==c0[0])
                    a,g=data['factors'][t][int(parity==1)]
                    assert a==int((b=='+')!=(name[0]=='P'))
                    assert g==(1-a if sum(bits)%2==0 else -1)
    assert data['checks']==expected
    assert len(required)==len(data['slots'])==(35 if d==6 else 3)
    assert len(expected)==(64 if d==6 else 4)
    assert set(data['slots'])==required
    assert len(rows)==(54 if d==6 else 2)
    assert all(0 in s for s in rows.values())
    def displacement(i):
        return tuple((int(i==k)-int(i==-k)) for k in range(1,d+1))
    # All translates with a common slot, before any periodic reduction.
    for _,pa,a in expected.values():
        for _,pb,b in expected.values():
            if pa!='X' or pb!='Z':
                continue
            odd=set()
            for s,i in a:
                for r,j in b:
                    if s==r:
                        u=tuple(x-y for x,y in zip(displacement(i),displacement(j)))
                        odd.symmetric_difference_update([u])
            assert not odd
    # For both pairs of orthogonal row spaces, test every relative translate.
    for pair in ('P','Z','X'):
        residue=set()
        for name,(_,_,support) in expected.items():
            if not name.startswith(pair+'0'):
                continue
            other=expected[pair+'1'+name[2:]][2]
            for s,i in support:
                for t,j in other:
                    v=tuple(x-y for x,y in zip(displacement(i),displacement(j)))
                    residue.symmetric_difference_update([(s,t,v)])
        assert not residue
    return expected


def rank(vectors):
    basis={}
    for v in vectors:
        while v:
            h=v.bit_length()
            if h not in basis:
                basis[h]=v
                break
            v^=basis[h]
    return len(basis)


def matrix(checks,group,d):
    positions={}
    out=[]
    for x in range(2**d):
        for key,(_,_,support) in sorted(checks.items()):
            if not key.startswith(group+'.'):
                continue
            code=0
            for s,k in support:
                pos=x if not k else x^(1<<(abs(k)-1))
                code^=1<<positions.setdefault((pos,s),len(positions))
            out.append(code)
    return out


def planes(c):
    b=matrix(c,'P0',2)
    a=matrix(c,'P1',2)
    # Compute homology images by listing every cycle, including zero.
    def profile(cols,other):
        def action(t):
            res=0
            for j,col in enumerate(cols):
                if (t>>j)&1:
                    res^=col
            return res
        rows=[sum(((v>>j)&1)<<i for i,v in enumerate(other)) for j in range(4)]
        assert all(action(r)==0 for r in rows)
        ans=[]
        for mask in range(256):
            cycles=[s for s in range(256) if s&mask==s and action(s)==0]
            k=rank(rows+cycles)-rank(rows)
            f=mask.bit_count()-2*rank([v for j,v in enumerate(cols) if mask>>j&1])
            ans.append((f,k))
        return ans
    p,r=profile(b,a),profile(a,b)
    for i,j in product(range(256),repeat=2):
        change=p[i][0]+r[j][0]-p[255-j][0]-r[255-i][0]
        assert p[i][1]+r[255-i][1]==2
        assert change==2*(p[i][1]+r[j][1]-2)
    return (p[0][0]+r[0][0]-p[255][0]-r[255][0])//2


def dimensions():
    for d in (3,6):
        obj=json.loads(Path(__file__).with_name('table%d.json'%d).read_text())
        if '--broken%d'%d in sys.argv:
            obj['checks']['P0.1'][2][1][1]=2
        c=validate(obj,d)
        delta=planes(c)
        assert delta==-2
        extra=0
        if d==6:
            ranks=[]
            for g in ['Z','X']:
                b=matrix(c,g+'0',d)
                a=matrix(c,g+'1',d)
                assert len(a)==len(b)==960
                ranks.append((rank(b),rank(a)))
                defect=len(a)-sum(ranks[-1])
                assert defect==15
                extra+=defect
            assert ranks==[(630,315),(630,315)] and extra==30, ranks
            assert 20*64-sum(pair[0] for pair in ranks)==20
            print('ranks',ranks,'defects 15,15; logical 20')
        for L in (2,3,5,16):
            exponent=extra+delta*L**(d-2)
            assert exponent==(30-2*L**4 if d==6 else -2*L)
        print('dimension',d,'plane factor 2^(-2L^%d), bulk exponent'%(d-2),extra)
    assert 3*108+22+30<=1000 and 2*25**6*2*(12+64)<10**11
    assert 20*6*4*2*2*6==11520 and 12*(1+30)==372
    assert R(3,2)*R(6,5)==R(9,5)<R(19,10)<2
    assert 2*(12+64)==152 and 2*(6+64)==140
    assert 2*(1-2**(-1/6))>1/10 and 2*(1-2**(-1/3))>1/10
    assert 20+11520*11522**29<11522**30
    assert 2*9**6+(20*6*2*9**6)**1.2<10**14
    assert (4+2)*10**14<10**16
    # Bound the positive series by a geometric majorant, in log units.
    logfirst=math.log(304)+6*math.log(3*10**16)+22*math.log(10)-999000
    logratio=7.2*math.log(2)+22*math.log(10)-999000
    assert logfirst<math.log(1/8) and logratio<math.log(.5)
    assert 1<R(7,6)<R(5,4)<R(3,2) and R(9,8)<R(7,6)


def finite(l,q):
    # Largest feasible y at zero tilt, then the optimal tilt. Use all line crossings.
    if math.isinf(q):
        return .25+min(.5,1/l if l else .5)/2
    end=min(1.,1/q) if q else 1.
    lines=[(.5,-.5)]
    if l:
        lines.append((1/l,-q/l))
    cuts={0.,end}
    def add(a,b):
        if b and 0<-a/b<end:
            cuts.add(-a/b)
    for a,b in lines:
        add(1-2*a,-1-2*b-1/math.sqrt(5))
        for u,v in lines:
            add(a-u,b-v)
        # derivative of x^2 - (c + d*x)^2
        c,d=1-2*a,-1-2*b
        add(-c*d,1-d*d)
    scores=[]
    for x in cuts:
        y=max(0.,min(a+b*x for a,b in lines))
        chi=min(x/math.sqrt(5),max(0,1-x-2*y))
        scores.append((1+x+2*y+chi+2*math.sqrt(max(0,x*x-chi*chi)))/4)
    return max(scores)


def scores():
    inf=math.inf
    assert finite(inf,inf)==.25 and finite(4,inf)==3/8
    assert finite(2,inf)==.5 and finite(0,inf)==.5
    assert finite(0,0)==finite(.5,1)==1 and finite(0,2)==.75
    assert abs(finite(2,2)-(3+math.sqrt(5))/8)<1e-14
    assert (1+.25)/4==5/16 and (1+.25)/2==5/8
    assert 2/(1/2)==4 and abs(math.log(3/2)+math.log(2/3))<1e-14
    for j in range(1,101):
        x=j/100
        v=finite(1/x,1/x)
        assert v>=.25+.75*x-1e-12
        chi=min(x/math.sqrt(5),1-x)
        p=(1+chi/x)/2
        excess=p*math.log(2*p)+(1-p)*math.log(2*(1-p))
        assert excess<=math.log(2) and x*(excess-30*math.log(2))<0
        assert abs(v-((x+math.sqrt(x*x-chi*chi))/2+(1-x+chi)/4))<1e-12
    print('tilt',finite(2,2),'mix',5/8,'classical',finite(4,inf),'mix',5/16)
    for ell in [0,.25,.5,1,1.25,1.5,2,3,4,8,math.inf]:
        for q in [0,.25,.5,1,1.25,1.5,2,3,4,8,math.inf]:
            if q>=ell:
                print('case',ell,q,'%.11f'%finite(ell,q))


if __name__=='__main__':
    dimensions()
    scores()
    print('PASS incidence')

"""Independent local reconstruction, row elimination, direct conic and Choi checks."""
from pathlib import Path
from itertools import combinations, product
import json
import math
import sys
import os
import warnings

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
warnings.filterwarnings('ignore',message='CUDA path could not be detected.*')
import numpy as np
import cvxpy as cp


def rebuild(d):
    # Scatter each physical row to all its incident columns with relative offsets.
    spec={}
    slots=['selector']
    def send(prefix,dirs,slot,step):
        key=prefix+'.'+''.join(sorted(dirs))
        spec.setdefault(key,['-' if prefix[0]=='P' else '+',
                             'X' if prefix=='X0' else 'Z',[]])[2].append([slot,step])
    for s in ['v','s']:
        slots.append(s)
        for i in (1,2):
            for t in (0,1):
                if s=='v':
                    send('P0',str(i),s,t*i)
                else:
                    send('P1',str(3-i),s,-t*i)
    if d==6:
        axes=set('123456')
        for tag,n in [('c',3),('f',5),('e',1)]:
            for face in combinations(sorted(axes),n):
                slot=tag+''.join(face)
                slots.append(slot)
                for a in axes:
                    if a in face and tag!='e':
                        for k in [0,-int(a)]:
                            send('X0' if tag=='c' else 'Z1',set(face)-{a},slot,k)
                    if a not in face and tag!='f':
                        for k in [0,int(a)]:
                            send('Z0' if tag=='c' else 'X1',set(face)|{a},slot,k)
    for item in spec.values():
        item[2].sort()
    return slots,spec


def reduce_rows(rows):
    # Low-to-high column elimination by row addition.
    rows=[v for v in rows if v]
    pivots=0
    while rows:
        col=min(v&-v for v in rows)
        pivot=next(v for v in rows if v&col)
        rows=[z for v in rows if (z:=(v^pivot if v&col else v))]
        pivots+=1
    return pivots


def build_rows(checks,group,dim):
    cells=sorted(k for k in checks if k[:2]==group)
    rows={}
    n=0
    for cell in cells:
        for x in product((0,1),repeat=dim):
            for s,step in checks[cell][2]:
                y=list(x)
                if step:
                    y[abs(step)-1]=1-y[abs(step)-1]
                i=(s,*y)
                rows[i]=rows.get(i,0)^(1<<n)
            n+=1
    return tuple(rows.values()),n


def check(d):
    data=json.loads(Path(__file__).with_name('table%d.json'%d).read_text())
    if '--broken%d'%d in sys.argv:
        data['checks']['P1.2'][0]='+'
    names,rules=rebuild(d)
    assert (len(names),len(rules))==((35,64) if d==6 else (3,4))
    assert sorted(data['slots'])==sorted(names)
    assert data['dimension']==d and data['checks']==rules and data['A']==1000000
    assert len(data)==6 and len(data['factors'])==2 and len(data['bonds'])==d
    for k in range(d):
        assert data['bonds'][str(k+1)]==[a^b for a in range(2) for b in range(2)]
    for side,pauli,sites in rules.values():
        for anchor in '-+':
            t=int(side==anchor)
            assert len(data['factors'][t])==2
            for assignment in range(1<<len(sites)):
                j=1-(assignment.bit_count()&1)
                # coefficients by selector, with -1 denoting an absent term
                target=([1,j-1] if t else [0,2*j-1])
                assert data['factors'][t][j]==target
    # Parity of each relative row offset, by collecting signed monomials.
    from collections import Counter
    def shift(x):
        result=np.zeros(d,dtype=int)
        if x:
            result[abs(x)-1]=int(np.sign(x))
        return result
    dots=Counter()
    for k in rules:
        if k[1]=='0':
            for s,i in rules[k][2]:
                for t,j in rules[k[0]+'1'+k[2:]][2]:
                    dots[k[0],s,t,tuple(shift(i)-shift(j))]+=1
    assert all(v%2==0 for v in dots.values())
    # Plane homology is tested independently using cuts through both cycles.
    plane=[]
    for family in ('P0','P1'):
        rows,n=build_rows(rules,family,2)
        assert n==8 and len(rows)==4
        cuts=(0x0c,0xa0) if family=='P0' else (0x0a,0xc0)
        # P1 edge indexed by the perpendicular primal direction.
        vals=[]
        for mask in range(1<<n):
            r=reduce_rows([v&mask for v in rows])
            w=reduce_rows([v&mask for v in rows+cuts])-r
            vals.append((mask.bit_count()/2-r,w))
        plane.append(vals)
    b,c=plane
    for m in range(256):
        for n in range(256):
            change=b[m][0]-c[255-m][0]+c[n][0]-b[255-n][0]
            assert change==b[m][1]+c[n][1]-2
    loss=round(b[-1][0]+c[-1][0])
    assert loss==2
    extra=0
    if d==6:
        # Independently count checks by the rank recursion on cellular chains.
        ranks=[0]
        for j in range(6):
            ranks.append(63*math.comb(6,j)-ranks[-1])
        code=64*math.comb(6,3)-ranks[3]-ranks[4]
        assert code==20
        for family,j in [('X',2),('Z',4)]:
            ranks_found=[]
            for label in '01':
                mat,n=build_rows(rules,family+label,6)
                ranks_found.append(reduce_rows(mat))
            assert ranks_found==[630,315]
            assert sorted(ranks_found)==sorted(ranks[j:j+2])
            assert n==960 and n-sum(ranks_found)==math.comb(6,j)==15
            extra+=n-sum(ranks_found)
            print(family,ranks_found,'defect',n-sum(ranks_found))
        assert extra==30
        print('logical',code)
    for L in [2,3,7,11]:
        exponent=extra-sum(loss for _ in product(range(L),repeat=d-2))
        assert exponent==(30-2*L**4 if d==6 else -2*L)
    print('dimension',d,'log2 ratio',extra,'minus',loss,'per plane')
    assert (2*6)*(1+3*2*5)==372 and 4*4*math.comb(6,3)*6**2==11520
    assert 4*76*25**6<10**11 and 30+2*11+6*(2*26+2)<=1000
    assert 140==2*(len(rebuild(6)[1])+6) and 152==140+12
    for dim in (3,6):
        assert (1-1/20)**dim>1/2
    assert 11521>11520+20/(11521**29)
    thick=2*9**6
    assert (10**14-thick)**5>(120*thick)**6 and 10**16//10**14>=10
    # At j>=1 use j^(36/5) <= 2^(8j) and e^999000 > 2^999000.
    prefactor=2*152*(3*10**16)**6
    assert (prefactor*4+1)*2**8*10**22 < 2**1000
    assert 1<9/8<7/6<5/4<3/2 and 1.5*1.2<1.9<2


def direct(ell,q):
    x,y,chi,v=cp.Variable(4)
    con=[x>=0,y>=0,chi>=0,chi<=x,x+2*y+chi<=1,cp.SOC(x,cp.hstack([v,chi]))]
    cost=cp.Constant(0)
    for mass,price in ((x,q),(y,ell)):
        if math.isinf(price):
            con.append(mass==0)
        else:
            cost+=mass*price
    con.append(cost<=1)
    problem=cp.Problem(cp.Maximize((1+x+2*y+chi+2*v)/4),con)
    result=problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10)
    assert problem.status in ('optimal','optimal_inaccurate')
    assert max(float(np.max(c.violation())) for c in con)<1e-7
    return result


def write():
    # The exact reduced state on reference and [two code levels, one default].
    # Syndrome correction permits tracing out the other 19 maximally mixed qubits.
    # Gibbs has weight p/2 on each code level, 1-p on the complement.
    phi=np.array([1,0,0,1])/math.sqrt(2)
    for x in [.1,.5,.8,1]:
        chi=min(x/math.sqrt(5),1-x)
        v=np.zeros(6)
        v[0],v[4]=math.sqrt((x+chi)/2),math.sqrt((x-chi)/2)
        code=np.outer(v,v)
        plain=np.diag([(1-x-chi)/2,(1-x+chi)/2])
        for p in [0,2.**-2,2.**(30-2*3**4)]:
            choi=code+np.kron(plain,np.diag([p/2,p/2,1-p]))
            ref=np.trace(choi.reshape(2,3,2,3),axis1=1,axis2=3)
            assert np.max(abs(ref-np.eye(2)/2))<1e-13
            assert np.linalg.eigvalsh(choi).min()>-1e-13
            ks=[np.kron(np.eye(2),k) for k in (np.eye(2,3),np.array([[0,0,0],[0,0,1]]))]
            out=sum(k@choi@k.T for k in ks)
            score=phi@out@phi
            if x==.5 and not p:
                print('half-price reference',ref.tolist(),'overlap',score)
                assert abs(score-(3+math.sqrt(5))/8)<1e-13
            if p:
                mean=np.diag(np.trace(choi.reshape(2,3,2,3),axis1=0,axis2=2))
                mask=mean>0
                cost=mean[mask]@np.log(mean[mask]/np.array([p/2,p/2,1-p])[mask])
                assert cost<=x*(-math.log(p)+math.log(2))+1e-12
    # Rare sign and default after reading, ordered as 00, 01, 10, 11.
    classical=np.diag([.25,.25,0,.5])
    assert abs(phi@classical@phi-3/8)<1e-14
    assert np.dot([.25,.75],[.5,.25])==5/16
    assert np.dot([.5,.5],[1,.25])==5/8
    assert abs(math.log(3)-math.log(2)-math.log(1.5))<1e-14
    print('mixtures',5/8,5/16,'classical',3/8)


if __name__=='__main__':
    check(3)
    check(6)
    write()
    grid=[0,.25,.5,1,1.25,1.5,2,3,4,8,math.inf]
    cases={(ell,q):direct(ell,q) for ell in grid for q in grid if ell<=q}
    for (ell,q),v in cases.items():
        print('case',ell,q,'%.11f'%v)
        if q<=1:
            assert abs(v-1)<1e-7
        if q==math.inf:
            assert abs(v-(.25+.5*min(.5,1/ell if ell else 1)))<1e-7
        if not ell and q:
            assert abs(v-(1+min(1,1/q))/2)<1e-7
    assert abs(cases[4,math.inf]-3/8)<1e-7
    assert abs(cases[2,2]-(3+math.sqrt(5))/8)<1e-7
    print('PASS dual')

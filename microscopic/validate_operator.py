"""Algebra and implementation tests. These do not certify signs in Bi-2212."""
from flint import ctx,arb,acb
from hamiltonian import Hamiltonian,Species,Mode,Potential,electrons,ZERO,apply,scale,abs3
from sector import Pair
from coulomb_gate import Cell
from instrument import real
from collections import defaultdict
from pathlib import Path
import json

def agree_pair():
    c=Cell()
    s=Pair(c)
    m=Hamiltonian([electrons(1),Species('nucleus',1,1,c.mass)],c.L,c.light,
          (Mode((0,0,1),(0,1,0)),Mode((0,0,-1),(0,1,0))))
    def index(state):
        q,spin,n=state
        x,y,z=q
        nucleus=(-x,-y,-z-n[0]+n[1])
        return ((((q,spin),),((nucleus,0),)),n)
    n=0
    for k in [ZERO,(1,0,0),(0,-1,0),(1,-1,1)]:
        for a in [0,1]:
            for photons in [(0,0),(1,0),(0,1),(1,1)]:
                st=(k,a,photons)
                u=index(st)
                assert max(abs3(k) for s in u[0] for k,_ in s)<=2
                op=m.act(u,2,2)
                two=s.act(st,4)
                sub=defaultdict(acb,{index(q):v for q,v in two.items() if
                      max(abs3(t) for s in index(q)[0] for t,_ in s)<=4})
                for r in set(op)|set(sub):
                    if not (op[r]-sub[r]).contains(0):
                        raise ArithmeticError((st,r,op[r],sub[r]))
                    n+=1
    return n

def exchange():
    e=Hamiltonian([electrons(2)],'1','137.036')
    p=(1,0,0)
    def difference(spin):
        s=((((ZERO,0),(p,spin)),),())
        return (e.act(s,1,1)[s]-e.kinetic(0,1)).real
    a=difference(0)
    b=difference(1)
    ov=e.spin(p,0)[0].real
    assert a<0 and (a+e.charge_scale*ov**2).contains(0) and b.contains(0)
    # Bosonic occupations at the same momentum have multiplicity two.
    bosons=Hamiltonian([Species('ion',1,2,'4')],'1','137.036')
    s=((((ZERO,0),(ZERO,0)),),())
    x=((((scale(-1,p),0),(p,0)),),())
    assert (bosons.act(s,0,1)[x]-real(2).sqrt()*bosons.charge_scale).contains(0)
    return (a,b)

def matter():
    # Electron antisymmetry, two identical nuclei and a neutral cell.
    from enclosure import low_state
    out=[]
    for comp in ('hardy','momentum'):
        h=Hamiltonian([electrons(2),Species('ion',1,2,'1')],'0.2','137.036',
            modes=[Mode((1,0,0),(0,0,1))],fields=[Potential((0,0,1),'3','1')],comparison=comp)
        cert,heat,basis=h.build(0,1)
        assert len(basis)==2
        for beta in ['0.001','0.04']:
            t=cert.thermal(beta,heat)
            out.append(dict(comparison=comp,beta=beta,dim=len(basis),defect=str(t.delta),
                           lower=str(t.lower),upper=str(t.upper),distance=str(t.distance)))
        if comp=='momentum':
            for r in [2,4,6]:
                c,he,_=h.build(0,0,r)
                cold=low_state(c,he,'150000')
                assert cold['distance']<real('0.19')
                out.append(dict(comparison=comp,beta='150000',dim=1,extra=r,
                              **{k:str(u) for k,u in cold.items()}))
    return out

def run():
    ctx.prec=152
    n=agree_pair()
    a,b=exchange()
    data=dict(operator_entries=n,exchange_equal=str(a),exchange_distinct=str(b),four_body=matter())
    (Path(__file__).resolve().parent/'data/validation.json').write_text(json.dumps(data,indent=2)+'\n')
    print(n,"entries compared, exchange and thermal checks passed")
if __name__=='__main__':run()

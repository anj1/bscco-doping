"""Exact symmetry expansion of the four published Bi-2212 structure inputs.
Parse only the audited CIF subset. All distances are in Angstrom.
"""
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import json,hashlib,re,itertools,math

ROOT=Path(__file__).resolve().parent
Z={'Bi':83,'Sr':38,'Ca':20,'Cu':29,'O':8}

def operation(s,xyz):
    entries=[t.strip() for t in s.split(',')]
    if sorted(t.lstrip('-') for t in entries)!=list('xyz'):raise ValueError(s)
    return tuple(((-1 if t.startswith('-') else 1)*xyz['xyz'.index(t[-1])])%1 for t in entries)

def parse(path):
    cell={}
    operations=[]
    atoms={}
    for line in path.read_text().splitlines():
        v=line.split()
        if not v:continue
        if v[0].startswith('_cell_'):cell[v[0]]=F(v[1])
        if v[0]=='_space_group_IT_number':assert v[1]=='123'
        if v[0].startswith("'"):operations.append(line.strip().strip("'"))
        if len(v)==8 and v[5]=='Uiso':
            assert F(v[1])==1 and v[7] in Z
            xyz=tuple(map(F,v[2:5]))
            for op in operations:
                xyz2=operation(op,xyz)
                assert atoms.setdefault(xyz2,v[7])==v[7]
    assert len(operations)==16 and all(cell['_cell_angle_'+k]==90 for k in ['alpha','beta','gamma'])
    abc=tuple(cell['_cell_length_'+t]for t in 'abc')
    assert abc[0]==abc[1]
    return abc,atoms

def expand():
    result=[]
    for line in (ROOT/'structures.sha256').read_text().splitlines():
        digest,file=line.split()
        path=ROOT/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        abc,atoms=parse(path)
        counts=Counter(atoms.values())
        assert counts==dict(Bi=8,Sr=8,Ca=4,Cu=8,O=32)
        # All Cu sites have the same vertical first apical oxygen distance.
        def dz(z,t):
            return min((z-t)%1,(t-z)%1)*abc[2]
        d={min(dz(r[2],u[2])for u,s in atoms.items() if s=='O' and u[:2]==r[:2])
            for r,s in atoms.items() if s=='Cu'}
        assert len(d)==1
        # Check the *entire* decoration has the smaller basal-plane translations.
        for delta in [(F(1,2),0,0),(0,F(1,2),0)]:
            assert all(atoms[tuple((a+b)%1 for a,b in zip(pt,delta))]==el for pt,el in atoms.items())
        result.append(dict(source=file,neutral_electrons=sum(Z[s]for s in atoms.values()),
            nuclei=len(atoms),multiplicities=dict(sorted(counts.items())),
            apical_A=str(d.pop()),cell_A=list(map(str,abc)),half_cell_translations=True))
    return result

def run():
    rows=expand()
    for item in rows:
        print(item['source'],item['nuclei'],item['neutral_electrons'],float(F(item['apical_A'])))
    print(rows[0]['multiplicities'])
    # Illustrative plane-wave size, not a lower bound on computational complexity.
    n=rows[0]['neutral_electrons']
    shell=5
    orbitals=2*(2*shell+1)**3
    size=math.comb(orbitals,n)
    effort=dict(electrons=n,cube_radius=shell,spin_orbitals=orbitals,
                Slater_determinants=str(size),decimal_digits=len(str(size)))
    print('digits in fermionic sector size',len(str(size)))
    (ROOT/'data').mkdir(exist_ok=True)
    (ROOT/'data/structures.json').write_text(json.dumps(dict(cells=rows,basis_example=effort),
                                               indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run()

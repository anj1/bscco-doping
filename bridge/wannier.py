"""Signed transfer between two facing Bi-2212 surfaces.

Use the published field in the Kreisel archive, in the grid metric of its
accompanying VESTA file. The raw wave function is not redistributed.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.signal import correlate

from bridge_output import save_json

ARCHIVE = '872ffc67b540a004e4c9cba507e3429e3a781e0de4b1ed00d5ff0bf53fdfbcb3'
URL = 'https://itp.uni-frankfurt.de/~kreisel/tb_models/1band/bscco_ak/1band_bscco_Wannier.tar.gz'
FILE = Path(__file__).resolve().parent/'inputs'/'wannier.json'
HBAR2_2M = 3.80998212  # eV angstrom^2
A = 3.83
DX = A/20
DZ = 15.445/100
BI = 21.589020090-15.445
ORDERS = {2: np.array([-1.,0,1])/2, 4: np.array([1.,-8,0,8,-1])/12}


def read_grid(archive):
    """Never unpack paths from the input archive onto the file system."""
    with open(archive, 'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=ARCHIVE:
            raise ValueError('unexpected Wannier archive')
        stream.seek(0)
        with tarfile.open(mode='r:gz',fileobj=stream) as files:
            xsf = files.extractfile('WanF_Bi_2Sr_2CaCu_2O_8_vac_100_100_100.xsf').read().decode()
            vesta = files.extractfile('WFBSCCO1band_Cudx2y2_0.00015.vesta').read().decode()
    # The XSF and VESTA headers disagree on the displayed extent. The O
    # sign changes and Cu peaks every 20 samples independently fix a.
    assert '19.150000 19.150000  15.445' in vesta
    text = xsf.split('BEGIN_DATAGRID_3D_UNKNOWN\n')[1].split('END_DATAGRID_3D')[0]
    lines = text.split('\n',5)
    assert list(map(int,lines[0].split()))==[101]*3
    w = np.fromstring(lines[5],sep=' ').reshape(101,101,101)
    assert np.isfinite(w).all()
    # The first XSF axis varies fastest. Fix the common, immaterial sign.
    w = w.transpose(0,2,1)*np.sign(w[11,50,51])
    assert np.unravel_index(np.argmax(abs(w)),w.shape)[0]==11
    assert np.linalg.norm(w-w[:,::-1])<1e-12
    assert np.linalg.norm(w+w.transpose(0,2,1))<1e-12
    return w


def slice_pair(field, iz, order):
    """Two outward-facing layers, with derivatives in their own outward axes."""
    c = ORDERS[order]
    k = len(c)//2
    if not k<=iz<len(field)-k:
        raise ValueError('derivative stencil leaves the vacuum grid')
    grad = (c@field[iz-k:iz+k+1].reshape(len(c),-1)).reshape(field.shape[1:])/DZ
    return field[iz], grad


def transfer(field, iz, offset=0, order=4, norm=None):
    """All aligned lateral displacements on the 20 samples per cell grid.

    Positive displacement moves the sample orbital relative to the tip.
    The flux sign is arbitrary globally. The relative signs are retained.
    """
    a, da = slice_pair(field,iz+offset,order)
    b, db = slice_pair(field,iz-offset,order)
    if norm is None:
        norm = np.sum(field*field)*DX**2*DZ
    # The facing tip's normal derivative changes sign in sample coordinates.
    raw = correlate(db,a,mode='full',method='fft')+correlate(b,da,mode='full',method='fft')
    raw *= -HBAR2_2M*DX**2/norm
    assert raw.shape==(201,201)
    return raw


def table(raw, half=False):
    """Project only roundoff onto C4v. A half-grid offset is a registry test."""
    symmetric = (raw+raw[::-1,:]+raw[:,::-1]+raw[::-1,::-1])/4
    symmetric = (symmetric+symmetric.T)/2
    assert np.linalg.norm(raw-symmetric)<1e-10*np.linalg.norm(raw)
    values = symmetric[10::20,10::20] if half else symmetric[::20,::20]
    return values


def record(raw, half):
    values = table(raw,half)
    b = (len(values)-1)/2
    coords = np.arange(len(values))-b
    def weight(r):
        mask = np.maximum(abs(coords[:,None]),abs(coords))<=r
        return float(np.linalg.norm(values[~mask])/np.linalg.norm(values))
    # Independent values on 0 <= y <= x. Save the sign even at tiny overlaps.
    terms = [[float(x),float(y),float(values[i,j])] for i,x in enumerate(coords)
             for j,y in enumerate(coords) if 0<=y<=x]
    return dict(terms=terms, norm_eV=float(np.linalg.norm(values)),
                omitted_fraction=[weight(r) for r in range(1,5)])


def build(archive):
    field = read_grid(archive)
    norm = float(np.sum(field*field)*DX**2*DZ)
    data = dict(source=URL,sha256=ARCHIVE, dx_A=DX,dz_A=DZ,Bi_A=BI,norm=norm,rows=[])
    for iz in range(54,79):
        t = transfer(field,iz,norm=norm)
        row = dict(iz=iz,separation_A=2*(iz*DZ-BI), integer=record(t,False), half=record(t,True))
        for name,offset,order in [('central',0,2),('plane',3,4)]:
            control = transfer(field,iz,offset,order,norm)
            ref,u = table(t),table(control)
            row[name] = record(control,False)
            row[name]['relative_difference']=float(np.linalg.norm(u-ref)/np.linalg.norm(ref))
            scale = (u*ref).sum()/(ref*ref).sum()
            row[name]['relative_shape']=float(np.linalg.norm(u-scale*ref)/np.linalg.norm(ref))
        data['rows'].append(row)
    return data


def surface(iz=65, kind='integer', radius=None, source=FILE):
    """Reconstruct T(s-a) on the signed square stencil from independent values."""
    if kind=='onsite':
        return np.zeros((1,2)),np.ones(1)
    if kind not in ('integer','half','central','plane'):
        raise ValueError(kind)
    row = next(r for r in json.loads(source.read_text())['rows'] if r['iz']==iz)
    terms = row[kind]['terms']
    items = {}
    for x,y,v in terms:
        if radius is not None and max(x,y)>radius:
            continue
        for a in (-1,1):
            for b in (-1,1):
                items[a*x,b*y]=items[b*y,a*x]=v
    if not items:
        raise ValueError('empty transfer stencil')
    return np.array(list(items)), np.array(list(items.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=build(args.archive)
    if args.check:
        old=json.loads(FILE.read_text())
        for prev,new in zip(old['rows'],data['rows'],strict=True):
            for kind in ('integer','half','central','plane'):
                np.testing.assert_allclose(prev[kind]['terms'],new[kind]['terms'],atol=1e-15,rtol=1e-12)
    else:
        save_json(FILE,data)
    for row in data['rows'][::5]:
        print(row['iz'],row['separation_A'],row['integer']['norm_eV'],row['plane']['relative_shape'])

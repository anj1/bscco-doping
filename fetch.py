"""Fetch selected public data from Vadnais et al. OSF 62fsa. Never execute remote code."""
import subprocess,json,re,hashlib
from pathlib import Path

def get(url):
    return subprocess.check_output(['curl','-fsSL','--proto','=https','--retry','2','--max-time','60',url])

if __name__=='__main__':
    path=Path('inputs')
    path.mkdir(exist_ok=True)
    for folder in ['6971e9a73de6cb376f36bb46','6971e7eefbf136a1143601fd','6971e7f5e1a27a6ea92605d6']:
        data=json.loads(get('https://api.osf.io/v2/nodes/62fsa/files/osfstorage/'+folder+'/'))
        assert not data['links']['next']
        for item in data['data']:
            name=item['attributes']['name']
            if not re.fullmatch(r'Apical[1234]\.gc[13]|msc_LattAv_16x16x4\.dat|msc_Omahonny_digitized\.txt',name):
                continue
            url=item['links']['download']
            assert url.startswith('https://osf.io/') or url.startswith('https://files.ca-1.osf.io/')
            blob=get(url)
            digest=hashlib.sha256(blob).hexdigest()
            print(name,url,digest,flush=True)
            (path/name).write_bytes(blob)

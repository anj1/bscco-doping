"""Retrieve public structural input, with no server-side code execution."""
from pathlib import Path
import hashlib,json,subprocess,re
BASE='https://api.osf.io/v2/nodes/62fsa/files/osfstorage/6971e790892cd13c2436d32c/'
ROOT=Path(__file__).resolve().parent
def lookup(url):
    assert url.startswith((BASE,'https://osf.io/download/','https://files.ca-1.osf.io/'))
    return subprocess.check_output(['curl','-fsSL','--proto','=https','--max-time','55','--retry','2',url])
def run():
    manifest=ROOT/'structures.sha256'
    expected={key:sha for sha,key in (row.split() for row in manifest.read_text().splitlines())} if manifest.exists() else {}
    found={}
    for page in ('','?page=2'):
        meta=json.loads(lookup(BASE+page))
        for row in meta['data']:
            att=row['attributes']
            name=att['name']
            if not re.fullmatch(r'Apical[1234]_Bi-2212_P4mmm_2x2\.cif',name):continue
            key='inputs/'+name
            digest=att['extra']['hashes']['sha256']
            if expected and expected.get(key)!=digest: raise ValueError(key)
            binary=lookup(row['links']['download'])
            if hashlib.sha256(binary).hexdigest()!=digest:raise ValueError(key)
            (ROOT/'inputs').mkdir(exist_ok=True)
            (ROOT/key).write_bytes(binary)
            found[key]=digest
            print(name,digest,flush=True)
    if len(found)!=4: raise FileNotFoundError('Incomplete set of Bi-2212 structures')
    if not expected: manifest.write_text(''.join(found[k]+'  '+k+'\n' for k in sorted(found)))
if __name__=='__main__':run()

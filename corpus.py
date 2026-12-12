"""Full-text audit. Keep counts, not copies, of local articles and supplements."""
from pathlib import Path
import re,subprocess
from bilayer import save

def run():
    rows=[]
    for path in sorted(Path('research').iterdir()):
        if path.is_dir():
            files=sorted(path.rglob('*.tex'))
            raw='\n'.join(f.read_text(errors='replace') for f in files)
            raw=re.sub(r'(?<!\\)%.*','',raw)
        elif path.suffix=='.pdf':
            raw=subprocess.check_output(['pdftotext',str(path),'-']).decode()
        else: continue
        text=' '.join(raw.lower().split())
        patterns=dict(bilayer='2212|bi-?2sr2|bscco',josephson='josephson|sjtm',
                      modulation='super.?modulat|super.?structur',charge='hole|doping|charge',
                      local='eels|local charge|local doping',over='over.?dop',under='under.?dop')
        rows.append(dict(source=path.name,chars=len(text),**{k:len(re.findall(v,text)) for k,v in patterns.items()}))
    save('corpus.csv',rows)
if __name__=='__main__': run()

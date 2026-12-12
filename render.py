"""Build editable documents with Pandoc and render PDF with headless LibreOffice."""
import sys,shutil,subprocess,tempfile,zipfile
from pathlib import Path
from lxml import etree as et

w='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
def put(parent,name,**params):
    e=parent.find(w+name)
    if e is None: e=et.SubElement(parent,w+name)
    for key,value in params.items(): e.set(w+key,str(value))
    return e

def pagination(files,sect,name):
    rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    rfile='word/_rels/document.xml.rels'
    root=et.fromstring(files[rfile])
    et.SubElement(root,root[0].tag,Id='rPageCount',Type=rel+'/footer',Target='footer1.xml')
    files[rfile]=et.tostring(root,encoding='utf-8',xml_declaration=True)
    meta=et.fromstring(files['[Content_Types].xml'])
    et.SubElement(meta,et.QName(et.QName(meta).namespace,'Override'),
                  PartName='/word/footer1.xml',
                  ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml')
    files['[Content_Types].xml']=et.tostring(meta,encoding='utf-8',xml_declaration=True)
    ref=et.Element(w+'footerReference')
    ref.set('{'+rel+'}id','rPageCount')
    ref.set(w+'type','default')
    sect.insert(0,ref)
    tag='Bi-2212    /    '+('SI Appendix' if name=='Appendix' else 'Research Report')
    f=et.Element(w+'ftr',nsmap={'w':w[1:-1]})
    p=put(f,'p')
    put(put(p,'pPr'),'jc',val='right')
    r=put(p,'r')
    pr=put(r,'rPr')
    put(pr,'color',val='436978')
    put(pr,'sz',val='17')
    put(pr,'rFonts',ascii='Liberation Sans',hAnsi='Liberation Sans')
    label=put(r,'t')
    label.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    label.text=tag+'     ·     '
    put(put(put(p,'fldSimple',instr=' PAGE '),'r'),'t').text='1'
    files['word/footer1.xml']=et.tostring(f,encoding='utf-8',xml_declaration=True)

def build(name):
    text=Path(name+'.md').read_text().replace('<!-- PAGE -->','BREAKHERE')
    pandoc=shutil.which('pandoc') or next((Path.home()/'src').glob('pandoc*/*/bin/pandoc'))
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'base.docx'
        subprocess.run([pandoc,'-f','markdown','-t','docx','-o',str(src)],input=text.encode(),check=True)
        with zipfile.ZipFile(src) as z: files={n:z.read(n) for n in z.namelist()}
        doc=et.fromstring(files['word/document.xml'])
        body=doc.find(w+'body')
        sect=body.find(w+'sectPr')
        put(sect,'pgSz',w=12240,h=15840)
        put(sect,'pgMar',top=930,bottom=900,left=1240,right=1240,footer=462)
        pagination(files,sect,name)
        references=False
        for p in body.findall(w+'p'):
            title=''.join(p.itertext())
            if 'BREAKHERE' in title:
                put(put(next(p.itersiblings(tag=w+'p')),'pPr'),'pageBreakBefore')
                body.remove(p)
                continue
            props=put(p,'pPr')
            style=put(props,'pStyle').get(w+'val','Normal')
            level={'Heading1':1,'Heading2':2,'Heading3':3}.get(style,0)
            caption=title.startswith('Fig.')
            references=references or title=='References'
            sz={1:39,2:27,3:23}.get(level,18 if references else 19 if caption else 20)
            put(props,'spacing',before=85 if level else 0,after=56 if references else 76,line=228 if references else 252,lineRule='auto')
            put(props,'jc',val='center' if p.find('.//'+w+'drawing') is not None else 'left')
            for r in p.iter(w+'r'):
                rp=r.find(w+'rPr')
                if rp is None:
                    rp=et.Element(w+'rPr')
                    r.insert(0,rp)
                face='Liberation Sans' if level or caption else 'Liberation Serif'
                put(rp,'rFonts',ascii=face,hAnsi=face)
                put(rp,'sz',val=sz)
                put(rp,'color',val='135673' if level else '182933')
        files['word/document.xml']=et.tostring(doc,encoding='utf-8',xml_declaration=True)
        with zipfile.ZipFile(name+'.docx','w',zipfile.ZIP_DEFLATED) as z:
            for key,value in files.items(): z.writestr(key,value)
        subprocess.run(['libreoffice','-env:UserInstallation='+Path(tmp).as_uri()+'/lo','--headless','--convert-to','pdf',name+'.docx'],check=True)
for name in sys.argv[1:]: build(name)

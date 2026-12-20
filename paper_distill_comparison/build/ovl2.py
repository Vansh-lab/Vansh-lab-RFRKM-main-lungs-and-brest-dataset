import subprocess,re,sys,os,shutil,tempfile
def overlaps(pdf):
    d=tempfile.mkdtemp()
    subprocess.run(['pdftohtml','-xml','-q','-noframes',pdf,os.path.join(d,'o')],capture_output=True)
    x=open(os.path.join(d,'o.xml'),encoding='utf8',errors='ignore').read()
    shutil.rmtree(d)
    res={}
    for pm in re.finditer(r'<page number="(\d+)".*?</page>',x,re.S):
        pg=int(pm.group(1)); body=pm.group(0)
        imgs=[tuple(int(v) for v in m) for m in re.findall(r'<image top="(-?\d+)" left="(-?\d+)" width="(\d+)" height="(\d+)"',body)]
        imgs=[(t,l,w,h) for t,l,w,h in imgs if w>250 and h>80]
        n=0
        for m in re.finditer(r'<text top="(-?\d+)" left="(-?\d+)" width="(\d+)" height="(\d+)"',body):
            t,l,w,h=[int(v) for v in m.groups()]
            for it,il,iw,ih in imgs:
                ix=min(l+w,il+iw)-max(l,il); iy=min(t+h,it+ih)-max(t,it)
                if ix>4 and iy>4: n+=1
        if n: res[pg]=n
    return res
if __name__=='__main__': print(overlaps(sys.argv[1]))

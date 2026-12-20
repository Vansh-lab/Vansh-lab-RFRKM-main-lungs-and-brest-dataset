import subprocess,re,sys
def overlaps(pdf):
    out=subprocess.run(['pdftotext','-bbox',pdf,'-'],capture_output=True,text=True).stdout
    pages=out.split('<page ')[1:]
    res={}
    for pi,pg in enumerate(pages,1):
        ws=[(float(a),float(b),float(c),float(d)) for a,b,c,d in re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)"',pg)]
        n=0
        for i in range(len(ws)):
            x0,y0,x1,y1=ws[i]
            for j in range(i+1,len(ws)):
                a0,b0,a1,b1=ws[j]
                ix=min(x1,a1)-max(x0,a0); iy=min(y1,b1)-max(y0,b0)
                if ix>1 and iy>2:
                    n+=1
        if n: res[pi]=n
    return res
if __name__=='__main__':
    print(overlaps(sys.argv[1]))

import subprocess, os, sys
from PIL import Image, ImageChops
ns={}; exec(open('eqs.py',encoding='utf8').read(),ns); E=ns['EQS']
open('eqs.md','w',encoding='utf8').write('\n\n'.join('$$%s$$'%l for _,l in E)+'\n')
subprocess.run(['pandoc','eqs.md','-o','eqs.docx'],check=True)
os.makedirs('eqimg',exist_ok=True)
for i,(n,l) in enumerate(E,1):
    tex=r'\documentclass[12pt]{article}\usepackage{amsmath,amssymb}\usepackage[paperwidth=20cm,paperheight=8cm,margin=0.3cm]{geometry}\pagestyle{empty}\begin{document}\begin{equation*}'+l+r'\end{equation*}\end{document}'
    open('e1.tex','w',encoding='utf8').write(tex)
    subprocess.run(['pdflatex','-interaction=batchmode','e1.tex'],stdout=subprocess.DEVNULL,check=True)
    subprocess.run(['pdftoppm','-r','400','-png','-singlefile','e1.pdf','e1'],check=True)
    im=Image.open('e1.png').convert('RGB'); bb=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
    im.crop((bb[0]-6,bb[1]-6,bb[2]+6,bb[3]+6)).save('eqimg/e%d.png'%i)
print('done',len(E))

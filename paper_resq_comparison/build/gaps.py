import subprocess,glob,sys
from PIL import Image
import numpy as np
pdf=sys.argv[1]
for f in glob.glob('gp-*.png'): 
    import os; os.remove(f)
subprocess.run(['pdftoppm','-r','40','-png',pdf,'gp'])
for f in sorted(glob.glob('gp-*.png')):
    im=np.array(Image.open(f).convert('L'))
    h=im.shape[0]
    body=im[int(h*0.07):int(h*0.93)]
    rows=np.where((body<200).sum(axis=1)>0)[0]
    last=rows.max() if len(rows) else 0
    frac=1-(last/body.shape[0])
    # biggest internal gap
    gaps=np.diff(rows); mg=gaps.max()/body.shape[0] if len(gaps) else 0
    print(f, 'bottom blank %.0f%%'%(frac*100), 'max internal gap %.0f%%'%(mg*100))

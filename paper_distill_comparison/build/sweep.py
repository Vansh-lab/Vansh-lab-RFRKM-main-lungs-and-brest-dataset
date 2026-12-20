import json,subprocess,sys
base=json.load(open('/tmp/B.json'))
res=[]
for sc in [0.94,0.97,1.0,1.03,1.06,1.1]:
    B={k:round(v*sc,2) for k,v in base.items()}
    subprocess.run(['bash','try.sh',json.dumps(B)],capture_output=True)
    pg=int([l for l in subprocess.run(['pdfinfo','paper_img.pdf'],capture_output=True,text=True).stdout.split('\n') if l.startswith('Pages')][0].split()[1])
    g=[int(l.split()[3].rstrip('%')) for l in subprocess.run(['python3','gaps.py','paper_img.pdf'],capture_output=True,text=True).stdout.strip().split('\n')]
    print(sc,pg,g,'max_mid',max(g[:-1]),'last',g[-1],flush=True)

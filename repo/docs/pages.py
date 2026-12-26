import json,subprocess,re,sys
k=json.load(open('keys.json')); out=subprocess.run(['pdftotext','-layout','case_study.pdf','-'],capture_output=True,text=True).stdout
pg=out.split('\f'); pages={}
start=next(i for i,t in enumerate(pg,1) if any(l.strip()=='1 Introduction' for l in t.splitlines()))
for i,t in enumerate(pg,1):
    if i<3: continue
    lines=[l.strip() for l in t.splitlines()]
    for h in k['heads']:
        if (h not in pages or h.startswith('Appendix')) and any(l==h for l in lines): pages[h]=i
    for lab in k['figs']+k['tabs']:
        if i>=start and lab not in pages and any(l.startswith(lab+':') and '....' not in l for l in lines): pages[lab]=i
json.dump({a:str(b) for a,b in pages.items()},open('pages.json','w'))
miss=[x for x in k['heads']+k['figs']+k['tabs'] if x not in pages]; print('pages',len(pg)-1,'missing',miss)
b=pages.get('1 Introduction'); e=pages.get('References'); print('body pages',b,'to',e-1 if e else None)

import sys,re,zipfile
src,dst=sys.argv[1],sys.argv[2]
A='&amp;'
R=[ # (old, new, expected count)
 ('(Yu 2021, China; Rivers 2021, Japan)','(Yu [19], China; Rivers [13], Japan)',1),
 ('(Tokiwa 2025, K-12)','(Tokiwa [16], K-12)',1),
 ('(Tokiwa 2025, K-12; Rivers 2021,','(Tokiwa [16], K-12; Rivers [13],',1),
 (f'(Poropat 2009; Mammadov 2022; Chen, Cheung, {A} Zeng 2025)','[2, 8, 12]',1),
 ('(Poropat 2009; Mammadov 2022)','[8, 12]',1),
 ('(Poropat, 2009; Mammadov, 2022)','[8, 12]',1),
 ('(Mammadov 2022: Asian','(Mammadov [8]: Asian',1),
 ('Mammadov (2022)','Mammadov [8]',2),
 ('(Tokiwa, 2026, DOI 10.21203/rs.3.rs-9513298/v1)','[17]',1),
 ('(The Culture Factor Group 2026)','[15]',1),
 ('The Culture Factor Group (2026; formerly Hofstede Insights)','The Culture Factor Group [15] (formerly Hofstede Insights)',2),
 ('The Culture Factor Group (2026)','The Culture Factor Group [15]',1),
 ('(A-28 Yu, China; A-31 Rivers, Japan)','(A-28 Yu [19], China; A-31 Rivers [13], Japan)',1),
 (f'(Hofstede {A} McCrae 2004)','[7]',None),
 (f'Hofstede {A} McCrae (2004)','Hofstede and McCrae [7]',None),
 ('(Hofstede 2001)','[5]',1),
 (f'(Hofstede, Hofstede, {A} Minkov 2010)','[6]',1),
 ('(McSweeney, 2002)','[9]',2),
 (f'(Minkov {A} Hofstede, 2014)','[10]',1),
 (f'(e.g., Minkov {A} Hofstede, 2014)','(e.g., [10])',1),
 ("Hofstede's (1986)","Hofstede's [4]",1),
 ('Hofstede (1986)','Hofstede [4]',1),
 ('Schmitt et al. (2007)','Schmitt et al. [14]',1),
 (f'Allik {A} McCrae (2004)','Allik and McCrae [1]',1),
 ('Chen et al. (2025)','Chen et al. [2]',1),
 ('A-25 Tokiwa (2025)','A-25 Tokiwa [16]',None),
 ('A-31 Rivers (2021)','A-31 Rivers [13]',None),
 ('(Page et al., 2021)','[11]',1),
 ('Adapted from Page et al. (2021), BMJ 372, n71.','Adapted from Page et al. [11].',1),
 ('A-26 Wang)','A-26 Wang [18])',1),
 ('A-28 Yu (China;','A-28 Yu [19] (China;',1),
 ('all-subject values from Tokiwa 2025, ','all-subject values from Tokiwa [16], ',1),
 ('(Cheung et al., 2003)','[3]',1),
]
z=zipfile.ZipFile(src); s=z.read('word/document.xml').decode()
body,refs=s.split('REFERENCES',1)
for old,new,exp in R:
    n=body.count(old)
    if n==0 or (exp is not None and n!=exp): print('COUNT',n,'expected',exp,':',old)
    body=body.replace(old,new)
s2=body+'REFERENCES'+refs
txt=re.sub(r'<[^>]+>','',body)
left=re.findall(r'[A-Z][a-zA-Z]+(?: et al\.)?,? \(?(?:19|20)\d\d\)?',txt)
print('LEFT:',[l for l in left if not re.match(r'(PRISMA|ICEEL|October|ACM|June)',l)])
for i in range(1,20): print(i, txt.count(f'[{i}]')+len(re.findall(rf'\[[\d, ]*\b{i}\b[\d, ]*\]',txt))-txt.count(f'[{i}]'), end='; ')
print()
zo=zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED)
for it in z.infolist():
    zo.writestr(it, s2.encode() if it.filename=='word/document.xml' else z.read(it.filename))
zo.close()

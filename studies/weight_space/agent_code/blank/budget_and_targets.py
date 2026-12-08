p='program_weights.py';s=open(p).read()
# Favor mineable stock with high unit price, particularly Nyxshard, before
# returning to an assayed low-price lode.
s=s.replace('weights["glob.0.weight"][4,4,1,1]=-.572','''weights["glob.0.weight"][4,4,1,1]=-.572
weights["glob.0.weight"][5,5,1,1]=1
weights["glob.0.weight"][5,4,1,1]=-.69''')
s=s.replace('block_threshold(12,3,20)','''block_threshold(12,3,8)
# Complete a survey waypoint when its center 4x4 pool is visible.
weights["glob.2.weight"][12:14,3,:,:]=0
weights["glob.2.weight"][12:14,3,2,2]=16''')
s=s.replace('block_threshold(14,4,1,8192)','block_threshold(14,4,1,8192)\nblock_threshold(24,5,1,8192)')
s=s.replace('            ranks=[(14,13),(12,3)]','            ranks=[(14,13),(12,3 if r>=6 else -7)]')
i=s.index('# After the lode is surveyed');e=s.index('goals=[]',i)
s=s[:i]+'''# Higher-value stock has its own priority in the main lode.
for br in (6,7):
    for c in range(4):
        ix=4*br+c
        present=unit(24*60+ix)-unit(25*60+ix)
        targets[1].append((21-.12*abs(8*c+4-16)-.15*(br-6),br*8+4,c*8+4,24,present))
''' +s[e:]
# Favor the correct depth when a horizontal approach skirts an obstruction.
i=s.index('    for cy,active_row')
s=s[:i]+'''    for a in (0,1):
        farther=(1 if a==0 else -1)*vertical
        term(a,-90*(routed(farther-1,z,farm,1-local)-routed(farther-2,z,farm,1-local)))
''' + s[i:]
# Do not burn credits indefinitely on cells during lode trips. Invest in
# reusable tank capacity ahead of a disposable extension.
s=s.replace('out[6]= -120+rule(495,auger,hold_big,tank0)+rule(480,auger,hold_big,s2(s1(s[26])),recall_done)','out[6]= -120+rule(505,auger,hold_big,tank0)+rule(495,auger,hold_big,s2(s1(s[26])),1-shield2-final)')
s=s.replace('out[14]= -120+rule(491,auger,have_kit,1-have_cell)+rule(482,final,have_cell,1-two_cells)','out[14]= -120+rule(496,auger,1-have_cell,shield2+final)+rule(483,final,have_cell,1-two_cells,tank0+s2(s1(s[26])))')
s=s.replace('out[17]= -120+rule(504,auger,hold_big,1-have_cell,tank0,1-shield2-final)','out[17]= -120+rule(483,auger,hold_big,have_kit,1-shield2-final,s2(s1.step((credits-420)/4)))')
s=s.replace('rule(485,auger,hold_big,have_kit,hull0,1-final)+','')
s=s.replace('out[9]= -120+rule(503,shield0,auger,hold_big)+rule(507,shield1)+rule(510,shield2,auger,have_cell,have_kit)','''big_tank=1-tank0-s2(s1(s[26]))
out[9]= -120+rule(509,shield0,auger)+rule(512,shield1)+rule(512,shield2,auger,have_cell)+rule(512,shield2,auger,1-have_cell,big_tank)+rule(485,final,have_kit,have_cell)''')
# The last term applies only at shield tier three; mask purchases at tier four.
s=s.replace('rule(485,final,have_kit,have_cell)','rule(485,s2(s1(s[43])),have_kit,have_cell)')
s=s.replace('out[20]= -120+rule(495,need_cell)+rule(495,service_cell,farm,1-recall)','out[20]= -120+rule(495,need_cell)+rule(495,service_cell,farm,1-recall,low_margin if False else s2(s1.step((home_hi+4-fuel)/3)))')
s=s.replace('low_margin if False else ','')
# A shorter downward charge can reserve hull while crossing the emergency
# deficit rows on a late departure with shield tier two.
s=s.replace('out[21]= -120','out[24]+=rule(490,emergency,within(77,77))\nout[21]= -120')
# Include expended resources in the surface sale decision.
s=s.replace('110*(1-cell)+160*(1-kit)','110*(1-cell)+80*(1-kit)')
open(p,'w').write(s)

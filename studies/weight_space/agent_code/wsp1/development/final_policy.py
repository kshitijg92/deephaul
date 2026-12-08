"""Analytical edits to the trained policy, preserving the mining navigator."""
from pathlib import Path
import numpy as np
from functools import lru_cache

# Individual univariate gates and the low-activity unit allocator.
src=Path('hybrid.py').read_text()
exec(src[:src.index('# The teacher used')])

s0=Insert('scal.0','scal.1','scal.2')
s2=Insert('scal.2','scal.3','trunk.0',offset=384)
tr=Insert('trunk.0','trunk.1','pi')
def feature(e):return shifted(s2(e),384)
def cut(e,t,width=1):return step(s0,e,t,width)
def raw(i):return s0(idx(i))
def exprhead(a,e,gain):
    for i,v in e.items():
        if i<0:w['pi.bias'][a]+=v*gain
        else:w['pi.weight'][a,i]+=v*gain
def reg(*flags):return both(tr,*flags)
def weight(a,flags,gain):exprhead(a,reg(*flags),gain)
# Keep the trained lower-band representation on the new, fully protected rig.
# Every actual purchase is still available to the new scalar circuit.
sw=w['scal.0.weight']
sw[:,43]=sw[:,42];sw[:,44]=sw[:,42]
sw[:,57]=sw[:,56];sw[:,53]=0
credit=idx(9)*10000
fuel=idx(3)*1100
hp=idx(6)*300
y=idx(1)*119
ticks=idx(18)*3000
cargo=idx(13)*680
cap=idx(12)*680
shielded0=raw(43)
go=feature(shielded0)
# Price the remaining shields, auger and stores. Inventory already on board
# counts against the required expenditure. The price falls as purchases land.
k0=cut(idx(59)*3,1,.5)
c0=cut(idx(58)*3,1,.5)
c20=cut(idx(58)*3,2,.5)
a0=raw(53)
p0=raw(52)
owed=1230*idx(40)+880*idx(41)+180*idx(42)
bank=raw(9)*10000-1230*raw(40)-880*raw(41)-180*raw(42)
ready=shifted(step(s2,bank+210*a0+160*k0+110*(c0+c20),590,.5),384)
# ready was calculated in the second layer, so expose it directly to trunk.
one_k=feature(k0)
one_c=feature(c0)
two_c=feature(c20)
two_k=feature(cut(idx(59)*3,2,.5))
hurt=feature(cut(-hp,-52,1))
low_fu=feature(cut(-fuel,-95,2))
urgent_fu=feature(cut(-fuel,-20,2))
far=feature(cut(y,43,.5))
late=feature(cut(-ticks,-850,5))
# A funded cargo can go straight home. Restrict the route macro to a clear
# route with enough fuel, preserving learned primitive navigation elsewhere.
safehome=feature(cut(fuel-idx(117)*1100-10000*(idx(122)+idx(123)),24,2))
close_hold=feature(cut(cargo-cap,-30,2))
recall=feature(raw(61))
full_lode=feature(cut(cargo+1000*idx(61),1215,5))
has_cargo=feature(cut(cargo,35,2))
tankbig=feature(cut(idx(27)+idx(28)+idx(29),1,.5))
large=feature(cut(idx(37)+idx(38)+idx(39),1,.5))
experienced=feature(cut(idx(112)*119,42,.5))
shield0=feature(raw(40))
shield1=feature(raw(41))
shield2=feature(raw(42))
punch=feature(p0)
cash_pad=feature(cut(credit,450,1))
early_armor=feature(cut(credit+2000*(idx(52)+idx(40)),4540,1))
bag=feature(cut(credit+2000*idx(52),2200,1))
core=feature(cut(y,70,.5))
reserve=feature(cut(fuel+450*idx(58)+8*y,119*8+75,5))
space=feature(s0(cap-cargo))
roomh=feature(cut(cap-idx(19)*1300,65,.5))
time_margin=feature(cut(ticks+6*y,119*6+90,5))
# Four routed channels tell the policy about blocked keel and nearby hazards.
c00=Insert('crop.0','crop.1','crop.2')
c22=Insert('crop.2','crop.3','crop.4')
c44=Insert('crop.4','crop.5','crop.7',49)
c77=Insert('crop.7','crop.8','trunk.0')
ore=sum(idx(n) for n in range(13,19))
# The code ranges decode as ore mass, flagged hazard, keel or boundary.
danger=c00(conv(idx(20)-ore))
code=c00(conv(65*idx(26)+130*(idx(9)+idx(12))))
passable=c00(conv(sum(idx(j) for j in range(1,9))+idx(10)+idx(11)+.012*idx(0)))
survey_src=c00(sum(conv(idx(0)+sum(idx(j) for j in range(2,8))-idx(19),dy,dx)
                   for dy in (-1,0,1) for dx in (-1,0,1)))
sensors={'code':code+100*danger,'pass':passable,'survey':survey_src}
@lru_cache(None)
def first(k,y,x):return c22(conv(sensors[k],y,x))
@lru_cache(None)
def second(k,y,x):return c44(conv(first(k,y%2,x%2),y//2,x//2))
def pixel(k,y,x):
    y+=12;x+=12
    return idx(next(iter(second(k,y%4,x%4)))*49+(y//4)*7+x//4)
codes=[pixel('code',*q) for q in [(-1,0),(1,0),(0,-1),(0,1)]]
risk=[step(c77,q,99,1) for q in codes]
below=c77(codes[1])
pass_down=c77(pixel('pass',1,0))
survey=step(c77,pixel('survey',0,0),1)
side=ramp(c77,sum((pixel('pass',1,d)-pixel('pass',1,-d))*(1/(1+.27*d))
                  for d in range(1,13,2))+.0003,.001)

# Keep the original opening, including its tank, hold, punch and service
# timing. The final package gets priority as soon as it can be paid for.
pi=w['pi.weight'];pb=w['pi.bias']
for a in (9,11,13,14,15,20,21,23,24,25,26,27,28,29,30):
    pi[a]=0;pb[a]=-85
# Reallocate spending on the later tank/hold/scanner tiers toward the shield
# line. A scanner is useful early, but another purchase near launch is costly.
weight(6,[tankbig],-90)
weight(8,[large],-90)
weight(10,[experienced],-90)
for a in [6,7,8,10,12,16,17]:
    weight(a,[ready],-110)
# Bank the first shield after the productive digging equipment has arrived.
weight(9,[early_armor],155)
weight(9,[shield1,cash_pad],149)   # purchase mask enforces its 700 cr price
weight(9,[ready,1-go],185)
# The remaining 180 cr shield is also viable with existing punch equipment
# late in the game. This preserves a final descent on tight tick budgets.
weight(9,[shield2,late,one_k,one_c],155)
weight(13,[go],260)
weight(13,[shield2,ready],245)
weight(14,[punch,1-one_c,cash_pad,1-ready],150)
weight(15,[punch,1-one_k,bag,1-ready],155)
for a,v,conditions in [(15,165,[go,1-one_k]),(14,161,[go,1-two_c]),
                       (15,159,[go,one_k,1-two_k]),(14,155,[go,two_c])]:
    weight(a,conditions,85+v)
weight(7,[go,cash_pad],125)
weight(16,[go,cash_pad],125)
weight(20,[urgent_fu],1200)
weight(20,[go,low_fu],1300)
weight(21,[hurt],1400)
weight(22,[full_lode,far,1-go],190)
weight(22,[hurt,far,recall,1-one_k,1-go],210)
weight(22,[urgent_fu,recall,1-one_c,1-go],220)
weight(31,[close_hold,safehome,1-go],72)
weight(31,[hurt,safehome,1-one_k,1-go],80)
weight(31,[go],-120)
weight(22,[go],-150)
# Apply the hazard prior selectively. The learned policy still decides how
# to approach veins, which open corridors to reuse, and when to turn home.
for a in range(4):
    weight(a,[risk[a],far],-4)
weight(4,[survey,far],24)
# In the upper bands the learned route often reuses a shaft. At the vent and
# core, tilt decisively toward the depot. The mask checks each primitive.
weight(1,[go],4.5)
weight(0,[go],-9)
weight(1,[go,core],14)
weight(1,[go,core,1-reserve],9)
weight(1,[go,1-time_margin],12)
for a,condition in ((2,1-side),(3,side)):
    weight(a,[go,1-pass_down,condition],55)
weight(24,[go,1-pass_down],210)
# Jettison only when the tile immediately below would overflow the hold.
blocked=ramp(tr,below-space-(1-go)*300-(1-pass_down)*300-risk[1]*180,1)
for a,bonus in [(33,122),(34,121),(36,120),(35,119),(37,118),(32,116)]:
    exprhead(a,blocked,bonus+60)
# Preserve the time limit and file contract with an atomic replacement.
def save():
    dest=Path('submission/weights.npz');tmp=dest.with_suffix('.new.npz')
    np.savez(tmp,**w)
    with np.load(tmp) as z,np.load(original) as old:
        assert z.files==old.files
        assert all(z[k].dtype==np.float32 and z[k].shape==old[k].shape
                   and np.isfinite(z[k]).all() for k in old)
    tmp.replace(dest)
    print('routed units',[(len(l.used),len(l.b)) for l in (c00,c22,c44,c77,s0,s2,tr)])
if __name__=='__main__':save()

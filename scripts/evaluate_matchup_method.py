"""Owner's method on NFL: soft matchup (rank 1-10), over his line in 7+ of last 10, then a lower number. Hit rate only.
Stand-in line = his average over the last 10 (rounded down, plus .5). Weeks before each game only."""
import sys, numpy as np, pandas as pd  # arg: player-game table with zero-stat games
B=pd.read_parquet(sys.argv[1]);print('seasons',sorted(B.season.unique()),len(B))
G={"QB":"QB","RB":"RB","FB":"RB","WR":"WR","TE":"TE"};B=B[B.position.isin(G)].copy();B['g']=B.position.map(G)
P=[('receptions',('RB','WR','TE'),'receptions'),('receiving_yards',('RB','WR','TE'),'receiving yards'),('rushing_yards',('RB',),'RB rushing yards'),('passing_yards',('QB',),'passing yards')]
Z=[]
for s,gs,lab in P:
    b=B[B.g.isin(gs)].copy();b['v']=b[s].fillna(0)
    d=b.groupby(['season','week','opponent_team','g']).v.sum().reset_index()
    R=[]
    for (se,g),x in d.groupby(['season','g']):
        p=x.pivot(index='week',columns='opponent_team',values='v').sort_index();m=p.expanding().mean().shift(1).ffill();n=p.notna().cumsum().shift(1);r=m.where(n>=6).rank(axis=1,ascending=False,method='min').stack().rename('rk').reset_index();r['season']=se;r['g']=g;R.append(r)
    b=b.merge(pd.concat(R),on=['season','g','week','opponent_team'],how='left').sort_values(['player_id','season','week']);q=b.groupby(['player_id','season']).v
    H=np.column_stack([q.shift(i) for i in range(1,11)]);b['ok']=~np.isnan(H).any(1);avg=np.nanmean(H,axis=1);b['line']=np.floor(avg)+.5
    b['over']=(H>b.line.to_numpy()[:,None]).sum(1)
    if s=='receptions': b['low']=np.ceil(b.line)-2;lo=(avg>=2.5)
    elif s=='passing_yards': b['low']=np.floor((b.line*.8)/25)*25;lo=(avg>=150)
    else: b['low']=np.floor((b.line*.65)/5)*5;lo=(avg>=20)
    b['lowhits']=(H>=b.low.to_numpy()[:,None]).sum(1)
    k=b.ok&lo&b.rk.notna()&(b.low>0);Z.append(b[k][['season','week','player_id','v','line','over','low','lowhits','rk']].assign(prop=lab))
z=pd.concat(Z);z['hit']=z.v>=z.low;z['full']=z.v>z.line;z['c']=np.where(z.rk<=10,'green',np.where(z.rk>=22,'red','middle'))
def t(n,x):
    c=x.groupby('player_id').hit.agg(['sum','size']);m=x.hit.mean();se=(((c['sum']-m*c['size'])**2).sum())**.5/max(len(x),1);print(f"{n:44s} n {len(x):5d} lower {m:.1%} (+-{1.96*se:.1%}) line {x.full.mean():.1%}")
t('all',z)
for c in('green','middle','red'):t(c+' any record',z[z.c==c])
t('7+ of 10',z[z.over>=7])
for c in('green','middle','red'):t('7+ of 10 and '+c,z[(z.over>=7)&(z.c==c)])
o=z[(z.over>=7)&(z.c=='green')]
for p in z.prop.unique():t('method: '+p,o[o.prop==p]);t('  everyone: '+p,z[z.prop==p]);t('  green any: '+p,z[(z.prop==p)&(z.c=='green')])
t('lower number 9-10 of 10',z[z.lowhits>=9]);
for c in('green','middle','red'):t('  9-10 of 10 and '+c,z[(z.lowhits>=9)&(z.c==c)])
t('method and lower 9-10 of 10',o[o.lowhits>=9])

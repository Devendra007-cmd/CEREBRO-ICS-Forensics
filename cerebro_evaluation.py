import os
os.environ['OMP_NUM_THREADS']='2'; os.environ['MKL_NUM_THREADS']='2'
import numpy as np,pandas as pd,torch,json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
from torch import nn
from pathlib import Path
P=Path(__file__).parent; torch.set_num_threads(2); torch.manual_seed(42); rng=np.random.default_rng(42)
def load(f):
 d=pd.read_csv(P/f,low_memory=False); d.columns=d.columns.str.strip(); d.Timestamp=pd.to_datetime(d.Timestamp.str.strip(),format='%d/%m/%Y %I:%M:%S %p'); return d.drop_duplicates().sort_values('Timestamp')
n=load('normal.csv'); a=load('attack.csv'); boundary=pd.Timestamp('2015-12-28'); pre=n[n.Timestamp<boundary]; cut=int(.8*len(pre)); tr=pre.iloc[:cut]; va=pre.iloc[cut:]; te=pd.concat([n[n.Timestamp>=boundary],a]).sort_values('Timestamp'); cols=[c for c in tr.columns if c not in ['Timestamp','Normal/Attack'] and pd.to_numeric(tr[c],errors='coerce').notna().all()]; print('features',len(cols),flush=True)
# Train-only feature eligibility; missing observations filled with training medians, if any
med=tr[cols].median(); scaler=MinMaxScaler().fit(tr[cols].fillna(med)); w=30
def prep(d):
 x=scaler.transform(d[cols].fillna(med)).astype('float32'); t=d.Timestamp.to_numpy().astype('datetime64[s]').astype('int64'); y=(d['Normal/Attack']=='Attack').to_numpy(); good=np.r_[False,np.diff(t)==1]; last=np.maximum.accumulate(np.where(~good,np.arange(len(t)),0)); ix=np.flatnonzero(np.arange(len(t))-last>=w); return x,t,y,ix
X,T,Y,I=prep(tr); V,VT,VY,VI=prep(va); Z,ZT,ZY,ZI=prep(te)
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.r=nn.LSTM(len(cols),16,batch_first=True); self.o=nn.Linear(16,len(cols))
 def forward(self,x): return self.o(self.r(x)[0][:,-1])
m=Model(); opt=torch.optim.Adam(m.parameters(),lr=.001); loss=nn.MSELoss(); offsets=np.arange(-w,0)
for ep in range(5):
 ix=rng.permutation(I[::30]); m.train(); ls=[]
 for j in range(0,len(ix),256):
  k=ix[j:j+256]; xx=torch.from_numpy(X[k[:,None]+offsets]); yy=torch.from_numpy(X[k]); opt.zero_grad(); l=loss(m(xx),yy); l.backward(); opt.step(); ls.append(l.item())
 print('epoch',ep+1,np.mean(ls),flush=True)
def err(x,ix):
 m.eval(); out=[]
 with torch.no_grad():
  for j in range(0,len(ix),1024):
   k=ix[j:j+1024]; pred=m(torch.from_numpy(x[k[:,None]+offsets])); out.append(((pred-torch.from_numpy(x[k]))**2).mean(1).numpy())
 return np.concatenate(out)
ifm=IsolationForest(n_estimators=100,max_samples=256,contamination='auto',random_state=42,n_jobs=2).fit(X[::10]); print('IF fit',flush=True)
iv=-ifm.score_samples(V[VI]); it=-ifm.score_samples(Z[ZI]); lv=err(V,VI); print('val LSTM done',flush=True); lt=err(Z,ZI); print('test LSTM done',flush=True)
# Validation-only empirical percentile mapping for scores in [0,1]
def pct(v,s): return np.searchsorted(np.sort(v),s,side='right')/len(v)
si=float(np.quantile(iv,.99)); sl=float(np.quantile(lv,.99)); hv=.5*pct(iv,iv)+.5*pct(lv,lv); ht=.5*pct(iv,it)+.5*pct(lv,lt); sh=float(np.quantile(hv,.99))
# Named simple baseline: robust median/IQR threshold
median=np.median(X,axis=0); q=np.quantile(X,[.25,.75],axis=0); spread=np.maximum(q[1]-q[0],.01); bv=np.max(abs(V[VI]-median)/spread,axis=1); bt=np.max(abs(Z[ZI]-median)/spread,axis=1); sb=float(np.quantile(bv,.99))
y=ZY[ZI]; results={}; preds={}
for name,s,th in [('IF',it,si),('LSTM',lt,sl),('Hybrid',ht,sh),('Robust threshold',bt,sb)]:
 pred=s>=th; preds[name]=pred; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[False,True]).ravel(); results[name]={'threshold':float(th),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'accuracy':float((tn+tp)/len(y)),'precision':float(tp/max(tp+fp,1)),'recall':float(tp/max(tp+fn,1)),'F1':float(2*tp/max(2*tp+fp+fn,1)),'FPR':float(fp/(fp+tn))}
print(results,flush=True)
# Contiguous labelled intervals, not verified attack scenario IDs; split at gaps too
ridx=np.flatnonzero(y); runs=np.split(ridx,np.flatnonzero((np.diff(ridx)!=1)|(np.diff(ZT[ZI[ridx]])!=1))+1); episodes=[]
for r in runs:
 if len(r)==0: continue
 hit=np.flatnonzero(preds['Hybrid'][r]); episodes.append({'start':str(pd.to_datetime(ZT[ZI[r[0]]],unit='s')),'records':len(r),'recall':float(preds['Hybrid'][r].mean()),'delay_seconds':int(ZT[ZI[r[hit[0]]]]-ZT[ZI[r[0]]]) if len(hit) else None})
blocks=ZT[ZI]//3600; uniq,inv=np.unique(blocks,return_inverse=True); pred=preds['Hybrid']; cnt=np.array([np.bincount(inv,weights=k,minlength=len(uniq)) for k in [~y&~pred,~y&pred,y&~pred,y&pred]]).T; draws=rng.integers(0,len(uniq),size=(1000,len(uniq))); sums=cnt[draws].sum(axis=1); tn,fp,fn,tp=sums.T; ci={k:np.quantile(v,[.025,.975]).tolist() for k,v in {'accuracy':(tn+tp)/sums.sum(1),'F1':2*tp/np.maximum(2*tp+fp+fn,1),'FPR':fp/np.maximum(fp+tn,1),'recall':tp/np.maximum(tp+fn,1)}.items()}
output={'features':cols,'excluded':[c for c in n.columns if c not in cols and c not in ['Timestamp','Normal/Attack']],'counts':{'train':len(tr),'validation':len(va),'test':len(te),'train_eligible':len(I),'validation_eligible':len(VI),'test_eligible':len(ZI),'test_normal':int((~y).sum()),'test_attack':int(y.sum()),'train_IF':len(X[::10]),'train_LSTM':len(I[::30])},'results':results,'episodes':episodes,'bootstrap_hour_blocks':len(uniq),'CI':ci,'versions':{'torch':torch.__version__},'notes':'New process-only experiment; equal weight fixed, not tuned; empirical percentile normalization; no protocol validation.'}; (P/'cerebro_results.json').write_text(json.dumps(output,indent=2)); torch.save(m.state_dict(),P/'cerebro_lstm.pt')

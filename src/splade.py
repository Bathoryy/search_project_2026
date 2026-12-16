import numpy as np
from pathlib import Path
from .cache import digest
from .ann.flat import top


def sparse_scores(postings, query_ids, query_values, n):
    scores=np.zeros(n,dtype=np.float32)
    for t,w in zip(query_ids,query_values):
        if w>0 and int(t) in postings:
            ids,values=postings[int(t)]; np.add.at(scores,ids,float(w)*values)
    return scores


class SPLADE:
    def __init__(self,model_name,revision=None,device='cpu',batch_size=8,doc_terms=128,query_terms=64,max_length=256):
        import torch
        from transformers import AutoModelForMaskedLM,AutoTokenizer
        self.torch=torch; self.device=device; self.batch_size=batch_size; self.doc_terms=doc_terms; self.query_terms=query_terms; self.max_length=max_length
        self.identity=[model_name,revision,doc_terms,query_terms,max_length]
        self.tokenizer=AutoTokenizer.from_pretrained(model_name,revision=revision)
        self.model=AutoModelForMaskedLM.from_pretrained(model_name,revision=revision,torch_dtype=torch.float16 if device=='cuda' else torch.float32).to(device).eval()

    def encode(self,texts,terms):
        torch=self.torch; ii=[]; vv=[]
        for start in range(0,len(texts),self.batch_size):
            inputs=self.tokenizer(texts[start:start+self.batch_size],padding=True,truncation=True,max_length=self.max_length,return_tensors='pt').to(self.device)
            with torch.inference_mode():
                logits=self.model(**inputs).logits
                pooled=(torch.log1p(torch.relu(logits))*inputs.attention_mask.unsqueeze(-1)).amax(1)
                v,i=pooled.topk(terms,dim=-1)
            ii.append(i.cpu().numpy().astype(np.int32)); vv.append(v.float().cpu().numpy())
        return np.concatenate(ii),np.concatenate(vv)

    def fit(self,docs,cache_dir):
        self.ids=np.array(sorted(docs)); root=Path(cache_dir); root.mkdir(parents=True,exist_ok=True)
        import hashlib
        h=hashlib.sha256(digest(self.identity).encode())
        for d in self.ids: h.update(digest([str(d),docs[d]]).encode())
        path=root/(h.hexdigest()+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as data: indices,values=data['indices'],data['values']
        else:
            parts=[]
            for i in range(0,len(self.ids),1024):
                part=root/(h.hexdigest()+f'.{i}.part.npz')
                if part.exists():
                    with np.load(part,allow_pickle=False) as data: v=(data['indices'],data['values'])
                else:
                    v=self.encode([docs[d] for d in self.ids[i:i+1024]],self.doc_terms)
                    with part.with_suffix('.tmp').open('wb') as f: np.savez(f,indices=v[0],values=v[1])
                    part.with_suffix('.tmp').replace(part)
                parts.append(v)
                if i%10240==0: print(f'SPLADE {min(i+1024,len(self.ids))}/{len(self.ids)}',flush=True)
            indices=np.concatenate([p[0] for p in parts]); values=np.concatenate([p[1] for p in parts])
            with path.with_suffix('.tmp').open('wb') as f: np.savez(f,indices=indices,values=values)
            path.with_suffix('.tmp').replace(path)
            for part in root.glob(h.hexdigest()+'.*.part.npz'): part.unlink()
        tokens=indices.ravel(); scores=values.ravel(); ds=np.repeat(np.arange(len(self.ids),dtype=np.int32),indices.shape[1]); keep=scores>0
        tokens,scores,ds=tokens[keep],scores[keep],ds[keep]; order=np.argsort(tokens,kind='stable'); tokens,scores,ds=tokens[order],scores[order],ds[order]
        terms,starts=np.unique(tokens,return_index=True); ends=np.r_[starts[1:],len(tokens)]
        self.postings={int(t):(ds[a:b],scores[a:b]) for t,a,b in zip(terms,starts,ends)}
        return self

    def search(self,query,k=100):
        i,v=self.encode([query],self.query_terms); scores=sparse_scores(self.postings,i[0],v[0],len(self.ids)); mask=scores>0
        return top(self.ids[mask],scores[mask],k)

import numpy as np
from .inverted_index import rank


def maxsim(q,d):
    if not len(q) or not len(d): return 0.0
    return float((q@d.T).max(axis=1).sum())


class ColBERT:
    def __init__(self,model_name,revision=None,device='cpu',batch_size=16,max_length=256):
        import torch
        from transformers import BertModel,BertPreTrainedModel,AutoTokenizer
        class Model(BertPreTrainedModel):
            def __init__(self,config):
                super().__init__(config); self.bert=BertModel(config); self.linear=torch.nn.Linear(config.hidden_size,128,bias=False); self.post_init()
            def forward(self,**kwargs): return self.linear(self.bert(**kwargs).last_hidden_state)
        self.torch=torch; self.device=device; self.batch_size=batch_size; self.max_length=max_length
        self.model,info=Model.from_pretrained(model_name,revision=revision,output_loading_info=True)
        if 'linear.weight' in info['missing_keys']: raise ValueError('Missing pretrained ColBERT projection')
        self.model=self.model.to(device).eval(); self.tokenizer=AutoTokenizer.from_pretrained(model_name,revision=revision)
        self.cache={}; self.cache_enabled=True

    def encode(self,texts,query=False):
        torch=self.torch; out=[]; tok=self.tokenizer
        for i in range(0,len(texts),self.batch_size):
            marker='[unused0]' if query else '[unused1]'
            inputs=tok(['. '+t for t in texts[i:i+self.batch_size]],padding='max_length' if query else True,truncation=True,max_length=32 if query else self.max_length,return_tensors='pt').to(self.device)
            inputs.input_ids[:,1]=tok.convert_tokens_to_ids(marker)
            mask=inputs.attention_mask.bool()
            if query:
                inputs.input_ids[~mask]=tok.mask_token_id
                valid=torch.ones_like(mask)
            else:
                valid=mask.clone()
                import string
                for char in string.punctuation:
                    valid &= inputs.input_ids!=tok.convert_tokens_to_ids(char)
            with torch.inference_mode(): x=torch.nn.functional.normalize(self.model(**inputs),dim=-1)
            out.extend([v[m].cpu().numpy() for v,m in zip(x,valid)])
        return out

    def rerank(self,query,candidates,documents,k=100):
        ids=list(dict.fromkeys(d for d,_ in candidates)); q=self.encode([query],True)[0]
        values={d:self.cache[(query,d)] for d in ids if self.cache_enabled and (query,d) in self.cache}
        missing=[d for d in ids if d not in values]
        for i in range(0,len(missing),self.batch_size):
            batch=missing[i:i+self.batch_size]; vec=self.encode([documents[d] for d in batch]); values.update({d:maxsim(q,x) for d,x in zip(batch,vec)})
        if self.cache_enabled: self.cache.update({(query,d):v for d,v in values.items()})
        return rank(values,k)

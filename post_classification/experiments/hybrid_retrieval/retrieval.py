"""CPU-only, source-preserving BM25 + dense retrieval. No answer/prediction inputs."""
from collections import Counter,defaultdict
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
from post_classification.extraction.pipeline import extraction_sources,separate_thread,category_handbook
from post_classification.extraction.schemas import FIELD_CONTEXT


@dataclass(frozen=True)
class Config:
    target_tokens:int=400
    max_tokens:int=500
    window_overlap:int=50
    lexical_top_k:int=10
    dense_top_k:int=10
    fused_top_k:int=3
    rrf_constant:int=60
    bm25_k1:float=1.5
    bm25_b:float=.75
    neighbor_paragraphs:int=1
    full_context_fallback:bool=False

    def __post_init__(self):
        if not 0<self.target_tokens<=self.max_tokens or not 0<=self.window_overlap<self.max_tokens-4:
            raise ValueError('Invalid chunk/window token limits')
        if min(self.lexical_top_k,self.dense_top_k,self.fused_top_k,self.rrf_constant)<=0:
            raise ValueError('Retrieval rank limits must be positive')
        if self.bm25_k1<=0 or not 0<=self.bm25_b<=1 or self.neighbor_paragraphs<0:
            raise ValueError('Invalid BM25/neighbor settings')


def key(unit):return (unit['source_id'],unit['block_id'])


def canonical(text):return re.sub(r'[\W_]','',text.casefold())


def patent_ids(text):
    # Keep complete original identifiers; normalization changes punctuation only.
    pattern=r'\b(?:PCT/[A-Z]{2}\d{4}/\d+|[A-Z]{2}[ \t-]*\d[\d,./-]{4,}\d(?:[ \t]*[A-Z]\d?)?)\b'
    return list(dict.fromkeys(re.findall(pattern,text)))


def explicit_entities(body):
    entities=[];unparsed=[]
    for line in body.splitlines():
        if re.match(r'^\s*(?:[*•-]|\d+[.)])\s+',line):entities.extend(patent_ids(line))
        match=re.match(r'\s*(?:inventors?|applicants?|assignees?|references?|발명자|출원인|양수인|인용문헌)\s*:\s*(.+)',line,re.I)
        if match:
            ids=patent_ids(match[1])
            if ids:entities.extend(ids)
            elif ';' in match[1]:entities.extend(v.strip() for v in match[1].split(';') if v.strip())
            else:unparsed.append(line)
    return list(dict.fromkeys(entities)),unparsed


def lexical(text,tokenizer):
    words=re.findall(r'[A-Za-z0-9]+|[가-힣]+',text)
    terms=['w:'+w.casefold() for w in words]
    for word in words:
        if re.search('[가-힣]',word):terms.extend('ko:'+t for t in tokenizer.tokenize(word) if t not in tokenizer.all_special_tokens)
    terms.extend('id:'+canonical(v) for v in patent_ids(text))
    return terms


def is_label(unit):
    text=unit['text'].strip()
    return (unit.get('kind') in ('section_header','heading','title') or
            (len(text)<180 and (text.endswith(':') or bool(re.match(r'^\d+[.)]?\s+[A-Z][A-Z ()/\-]+$',text)))))


def email_body(units,context):
    value=(context or {}).get('email',{}).get('full_body')
    return value if value is not None else '\n\n'.join(u['text'] for u in units if u['source_id']=='email' and u['block_id'].startswith('body:'))


def eligible_units(units,context):
    _,_,_,_,audit=extraction_sources(units,context)
    omitted={(r['source_id'],r['block_id']) for r in audit['omissions']}
    cut=len(separate_thread(email_body(units,context))['current_body'])
    eligible=[];mandatory=[];offset=0
    for u in units:
        k=key(u)
        if k in omitted or not u['text'].strip():continue
        if u['source_id']=='email':
            if u['block_id'].startswith('body:'):
                start=u.get('offset',offset);offset=start+len(u['text'])+2
                (eligible if start>=cut else mandatory).append(u)
            elif u['block_id']!='classification':mandatory.append(u)
        else:eligible.append(u)
    return eligible,mandatory


def chunks_for(units,context,tokenizer,config):
    eligible,mandatory=eligible_units(units,context);order={key(u):i for i,u in enumerate(units)}
    groups=defaultdict(list)
    for u in eligible:groups[u['source_id'],u.get('page')].append(u)
    count=lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    chunks=[]
    def emit(refs,text,**extra):
        refs=sorted(set(refs),key=order.get)
        chunks.append({'id':f'chunk_{len(chunks):05d}','block_ids':[list(k) for k in refs],
            'text':text,'embedding_tokens':count(text),**extra})
    for (sid,page),source in groups.items():
        tables=defaultdict(list)
        for u in source:
            if u.get('cell') and 'row' in u:tables[u['block_id'].split(':cell:')[0]].append(u)
        atoms=[];seen_rows=set()
        for i,u in enumerate(source):
            if u.get('cell') and 'row' in u:
                table=u['block_id'].split(':cell:')[0];row=u['row'];identity=(table,row)
                if identity in seen_rows:continue
                seen_rows.add(identity);cells=tables[table];header=min(c['row'] for c in cells)
                group=[c for c in cells if c['row']==header or c['row']<=row<c['row']+c.get('row_span',1)]
            elif is_label(u):
                group=[u]
                if i and not source[i-1].get('cell'):group.insert(0,source[i-1])
                for v in source[i+1:i+3]:
                    if v.get('cell') or is_label(v):break
                    group.append(v)
            else:group=[u]
            atoms.append(group)
        pending=[]
        def flush():
            if pending:
                values={key(u):u for u in pending};refs=sorted(values,key=order.get)
                emit(refs,'\n'.join(values[k]['text'] for k in refs),source_id=sid,page=page)
        for group in atoms:
            values={key(u):u for u in group};text='\n'.join(u['text'] for u in values.values())
            if count(text)>config.max_tokens:
                flush();pending=[]
                if len(values)==1:
                    # Index windows only: the prompt always receives the entire original block.
                    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
                    offsets=encoded['offset_mapping'];width=config.max_tokens-4;step=width-config.window_overlap
                    for start in range(0,len(offsets),step):
                        end=min(start+width,len(offsets));a=offsets[start][0];b=offsets[end-1][1]
                        emit(list(values),text[a:b],source_id=sid,page=page,index_span=[a,b],whole_block_expansion=True)
                        if end==len(offsets):break
                else:emit(list(values),text,source_id=sid,page=page,oversized_atomic_group=True)
                continue
            combined={key(u):u for u in pending+group};n=count('\n'.join(u['text'] for u in combined.values()))
            if pending and n>config.max_tokens:flush();pending=[]
            pending.extend(group)
            if count('\n'.join(u['text'] for u in {key(v):v for v in pending}.values()))>=config.target_tokens:
                flush();pending=[]
        flush()
    return chunks,[list(key(u)) for u in mandatory]


def queries_for(categories,registry):
    return {category+':'+d.key:category_handbook(category).splitlines()[0]+'\n'+d.label+'\n'+FIELD_CONTEXT[d.key]
            for category in categories for d in registry.definitions(category) if d.key!='request_type'}


def embed_cached(texts,encoder,cache,batch_size=4):
    import torch
    cache.mkdir(parents=True,exist_ok=True);keys=[];missing={};hits=0
    recipe={'revision':encoder.revision,'pooling':'sentence-transformers-normalized-v1','max_tokens':8192,'device':'cpu'}
    for text in texts:
        k=sha256(json.dumps([recipe,text],sort_keys=True,ensure_ascii=False).encode()).hexdigest();keys.append(k)
        if (cache/(k+'.npy')).exists():hits+=1
        else:missing[k]=text
    pending=list(missing.items())
    for i in range(0,len(pending),batch_size):
        batch=pending[i:i+batch_size]
        with torch.inference_mode():vectors=encoder.model.encode([t for _,t in batch],batch_size=batch_size,
            normalize_embeddings=True,convert_to_numpy=True,device='cpu',show_progress_bar=False)
        for (k,_),v in zip(batch,vectors):np.save(cache/(k+'.npy'),v,allow_pickle=False)
        print(f'CPU embeddings {min(i+batch_size,len(pending))}/{len(pending)}; cache hits {hits}',flush=True)
    vectors=np.asarray([np.load(cache/(k+'.npy'),allow_pickle=False) for k in keys])
    return vectors,{'cache_hits':hits,'cache_misses':len(missing),'recipe':recipe}


class HybridIndex:
    def __init__(self,chunks,vectors,tokens,query_keys,query_vectors,config=Config()):
        self.chunks=chunks;self.vectors=np.asarray(vectors);self.tokens=tokens
        self.queries=dict(zip(query_keys,query_vectors));self.config=config
        self.tf=[Counter(t) for t in tokens];self.df=Counter(t for row in self.tf for t in row)
        self.lengths=np.asarray([len(t) for t in tokens]);self.avg=float(self.lengths.mean()) if len(tokens) else 1

    def rank(self,query_key,query_tokens):
        n=len(self.chunks)
        if not n:return {'bm25':[],'dense':[],'fused':[]}
        scores=np.zeros(n)
        for term in set(query_tokens):
            if term not in self.df:continue
            idf=np.log(1+(n-self.df[term]+.5)/(self.df[term]+.5))
            tf=np.asarray([row.get(term,0) for row in self.tf]);k=self.config.bm25_k1
            scores+=idf*tf*(k+1)/(tf+k*(1-self.config.bm25_b+self.config.bm25_b*self.lengths/max(self.avg,1)))
        dense=self.vectors@self.queries[query_key]
        bm=sorted((i for i in range(n) if scores[i]>0),key=lambda i:(-scores[i],i))[:self.config.lexical_top_k]
        ds=sorted(range(n),key=lambda i:(-dense[i],i))[:self.config.dense_top_k]
        fused=defaultdict(float)
        for ranks in (bm,ds):
            for rank,i in enumerate(ranks,1):fused[i]+=1/(self.config.rrf_constant+rank)
        ranked=sorted(fused,key=lambda i:(-fused[i],i))[:self.config.fused_top_k]
        def rows(ids,values):return [{'chunk_id':self.chunks[i]['id'],'score':float(values[i])} for i in ids]
        return {'bm25':rows(bm,scores),'dense':rows(ds,dense),'fused':rows(ranked,fused)}


def closure(ids,units,config):
    selected=set(ids);by_source=defaultdict(list)
    for u in units:by_source[u['source_id'],u.get('page')].append(u)
    for source in by_source.values():
        positions=[i for i,u in enumerate(source) if key(u) in ids]
        for i in positions:
            u=source[i]
            if u.get('cell') and 'row' in u:
                table=u['block_id'].split(':cell:')[0];cells=[v for v in source if v.get('cell') and v['block_id'].split(':cell:')[0]==table]
                header=min(v['row'] for v in cells)
                selected.update(key(v) for v in cells if v['row']==header or v['row']<=u['row']<v['row']+v.get('row_span',1))
            else:
                lo=max(0,i-config.neighbor_paragraphs);hi=i+config.neighbor_paragraphs+1
                selected.update(key(v) for v in source[lo:hi] if not v.get('cell'))
                for v in reversed(source[max(0,i-8):i]):
                    if is_label(v):selected.add(key(v));break
    return selected


class Selector:
    def __init__(self,index,query_tokens,budget,config=Config()):
        self.index=index;self.query_tokens=query_tokens;self.budget=budget;self.config=config

    def select(self,category,registry,units,context,system,count):
        started=time.perf_counter();eligible,mandatory=eligible_units(units,context);available={key(u):u for u in eligible}
        def render(ids):
            repeated,items,*_=extraction_sources(units,context,selected_ids=ids)
            return [{'role':'system','content':system},{'role':'user','content':repeated+'\n\nATTACHMENTS AND QUOTED HISTORY\n'+'\n\n'.join(items)}]
        costs={}
        def cost(ids):
            identity=frozenset(ids)
            if identity not in costs:costs[identity]=count(render(identity))
            return costs[identity]
        base=cost(set());rankings={};candidates={};by_id={c['id']:c for c in self.index.chunks}
        entities,unparsed=explicit_entities(separate_thread(email_body(units,context))['current_body'])
        metadata={'input_budget':self.budget,'config':asdict(self.config),'mandatory_tokens':base,
            'mandatory_block_ids':[list(key(u)) for u in mandatory],'explicit_entities':entities,
            'unparsed_explicit_lists':unparsed,'full_context_fallback':False}
        if base>self.budget:return {**metadata,'status':'mandatory_overflow','selected_block_ids':[],
                                   'selection_seconds':time.perf_counter()-started}
        for d in registry.definitions(category):
            if d.key=='request_type':continue
            query_key=category+':'+d.key;ranking=self.index.rank(query_key,self.query_tokens[query_key]);rankings[d.key]=ranking
            for hit in ranking['fused']:
                cid=hit['chunk_id']
                if cid not in candidates:
                    expanded=closure({tuple(k) for k in by_id[cid]['block_ids']},eligible,self.config)
                    candidates[cid]={'ids':expanded,'fields':set(),'score':0}
                candidates[cid]['fields'].add(d.key);candidates[cid]['score']+=hit['score']
        selected=set();chosen=[];covered=set();not_fitting=set()
        def entity_present(entity,ids):return any(canonical(entity) in canonical(available[k]['text']) for k in ids if k in available)
        # Reserve available anchors for explicit lists; never search using gold or predictions.
        for entity in entities:
            if entity_present(entity,selected):continue
            pool=[cid for cid,c in candidates.items() if entity_present(entity,c['ids'])]
            pool.sort(key=lambda cid:(cost(selected|candidates[cid]['ids']),-candidates[cid]['score'],cid))
            for cid in pool:
                if cost(selected|candidates[cid]['ids'])<=self.budget:
                    selected.update(candidates[cid]['ids']);chosen.append(cid);covered.update(candidates[cid]['fields']);break
        while True:
            options=[]
            for cid,c in candidates.items():
                if c['ids']<=selected:continue
                total=cost(selected|c['ids'])
                if total>self.budget:not_fitting.add(cid);continue
                gain=len(c['fields']-covered)+.25*c['score']
                new_source=len({k[0] for k in c['ids']}-{k[0] for k in selected})
                options.append((gain/max(total-cost(selected),1),c['score'],new_source,cid))
            if not options:break
            options.sort(key=lambda x:(-x[0],-x[1],-x[2],x[3]));cid=options[0][3]
            selected.update(candidates[cid]['ids']);chosen.append(cid);covered.update(candidates[cid]['fields'])
        ordered=[list(key(u)) for u in units if key(u) in selected]
        gaps=[e for e in entities if not entity_present(e,selected)]
        fallback=bool(gaps and self.config.full_context_fallback)
        retained={f:[hit['chunk_id'] for hit in r['fused'] if candidates[hit['chunk_id']]['ids']<=selected] for f,r in rankings.items()}
        return {**metadata,'status':'full_context_fallback' if fallback else 'bounded',
            'full_context_fallback':fallback,'rankings':rankings,'chosen_chunks':chosen,
            'selected_block_ids':ordered,'candidate_block_count':len(set().union(*(c['ids'] for c in candidates.values()))) if candidates else 0,
            'selected_tokens':cost(selected),'retained_top_chunks_per_field':retained,
            'fields_without_retained_candidate':[f for f,v in retained.items() if not v],
            'explicit_entity_gaps':gaps,'budget_excluded_chunks':sorted(not_fitting-set(chosen)),
            'selection_seconds':time.perf_counter()-started}

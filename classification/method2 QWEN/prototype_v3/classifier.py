"""Frozen v1 guidance; independent thinking/evidence-first experiment factors."""
from pathlib import Path
import json
import sys
import time
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from ollama import Client

METHOD=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(METHOD))
from classify import Category, Result, MODEL, TokenBudget, ClassificationError, hash_text, runtime_version

OPTIONS={'temperature':0,'num_ctx':24576,'num_predict':8192}
VARIANTS={'A':{'think':True,'evidence_first':False},
          'B':{'think':False,'evidence_first':True},
          'C':{'think':True,'evidence_first':True}}
EVIDENCE_INSTRUCTION='''Before selecting categories, generate brief exact evidence quotes, then identify the current intent, and only then choose category IDs.
Include a short subject quote and a short current-body quote when available. Use quoted history only when needed to interpret the current request, and identify it as quoted_history.
The subject helps frame intent but may be stale. If it conflicts with the current body's request, prioritize the current request. A topic mentioned in the subject/history does not by itself request that service.
Describe current_intent in one concise sentence: requested action, target application, filing stage and who must act when relevant. Mark missing facts as unknown rather than inventing them.
Generate JSON fields in exactly this order: evidence, current_intent, categories. Quotes must be copied, not paraphrased or shortened with ellipses. Return only JSON matching the schema.'''


class Evidence(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    source:Literal['subject','current_body','quoted_history']
    quote:str=Field(min_length=1,max_length=200)


class EvidenceResult(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    evidence:list[Evidence]=Field(min_length=1,max_length=4)
    current_intent:str=Field(min_length=1,max_length=400)
    categories:list[Category]=Field(min_length=1,max_length=11)

    @field_validator('categories')
    @classmethod
    def unique(cls,values):
        if len(values)!=len(set(values)):raise ValueError('Duplicate categories')
        return sorted(values)


def check_quotes(evidence,subject,body):
    checked=[]
    for item in evidence:
        field=subject if item['source']=='subject' else body
        position=field.find(item['quote'])
        checked.append({**item,'verbatim':position>=0,'offset':position if position>=0 else None,
                        'temporal_scope_verified':None if item['source']!='subject' else True})
    return checked


class V3Classifier:
    def __init__(self,variant,*,client=None,budget=None):
        self.variant=variant;self.mode=VARIANTS[variant]
        self.client=client or Client(host='http://127.0.0.1:11434',trust_env=False,timeout=1200.)
        self.budget=budget or TokenBudget()
        baseline=METHOD/'results/prototype-v1'
        self.baseline=json.loads((baseline/'manifest.json').read_text())['configuration']
        snapshot=(baseline/'system_prompt_snapshot.md').read_text()
        prefix,sep,raw_schema=snapshot.rpartition('\n\nOutput schema:\n')
        if not sep:raise ValueError('Missing frozen v1 schema delimiter')
        context=(METHOD.parent/'knowledge/qwen_classification_context.md').read_text()
        prompt=(METHOD/'prompts/classify_system.md').read_text()
        if hash_text(context)!=self.baseline['context_sha256'] or hash_text(prompt)!=self.baseline['prompt_sha256']:
            raise ValueError('Original v1 prompt/context changed')
        if json.loads(raw_schema)!=Result.model_json_schema():raise ValueError('Original schema changed')
        self.schema=EvidenceResult.model_json_schema() if self.mode['evidence_first'] else Result.model_json_schema()
        if self.mode['evidence_first']:
            instruction=prompt.replace('Return only JSON matching the schema, without explanations or extra fields.\n','')
            self.system=instruction+'\n'+EVIDENCE_INSTRUCTION+'\n\n'+context+'\n\nOutput schema:\n'+json.dumps(self.schema,sort_keys=False)
        else:
            self.system=snapshot
        self.config={'variant':variant,'factors':self.mode,'model':MODEL,'options':OPTIONS,
                     'keep_alive':'10m','concurrency':1,'stream':False,
                     'system_sha256':hash_text(self.system),'context_sha256':hash_text(context),
                     'schema_sha256':hash_text(json.dumps(self.schema,sort_keys=True)),
                     'tokenizer':self.budget.version,'uncertainty_policy':'same_as_v1_model_outputs_11_when_unsure',
                     'evidence_instruction':EVIDENCE_INSTRUCTION if self.mode['evidence_first'] else None,
                     'budget_comparison_note':'All v3 variants use 24576 context/8192 generation; historical v1 used 16384/2048. Thinking and final-answer tokens share the generation allowance.',
                     'factor_scope_note':'Evidence-first includes evidence/intent fields and subject/current-body guidance; it is not a pure JSON-key-order ablation.'}

    def preflight(self):
        model=next((m for m in self.client.list().models if m.model==MODEL),None)
        if model is None:raise ClassificationError('model_not_installed')
        shown=self.client.show(MODEL)
        capabilities=shown.model_dump().get('capabilities',[])
        if 'thinking' not in capabilities:raise ClassificationError('thinking_not_supported')
        self.config.update(model_digest=model.digest,ollama_version=runtime_version(),
                           template_sha256=hash_text(shown.template or ''),capabilities=capabilities)
        for k in ('model','model_digest','ollama_version','template_sha256','tokenizer'):
            if self.config[k]!=self.baseline[k]:raise ValueError('V1 invariant changed: '+k)
        return self.config

    def messages(self,subject,body):
        return [{'role':'system','content':self.system},
                {'role':'user','content':json.dumps({'subject':subject,'body':body},ensure_ascii=False)}]

    def count(self,messages):
        return len(self.budget.tokenizer.apply_chat_template(messages,tokenize=True,
                   add_generation_prompt=True,enable_thinking=self.mode['think']))

    def predict(self,subject,body):
        messages=self.messages(subject,body);expected=self.count(messages)
        if expected+OPTIONS['num_predict']+256>OPTIONS['num_ctx']:
            raise ClassificationError('context_budget_exceeded')
        started=time.perf_counter()
        response=self.client.chat(model=MODEL,messages=messages,format=self.schema,
                    think=self.mode['think'],stream=False,options=dict(OPTIONS),keep_alive='10m')
        raw=response.model_dump();elapsed=time.perf_counter()-started
        timing={'wall_seconds':elapsed,'estimated_prompt_tokens':expected,
                **{k:raw.get(k) for k in ('load_duration','prompt_eval_count','prompt_eval_cached_count',
                                         'prompt_eval_duration','eval_count','eval_duration','total_duration')}}
        result={'raw_content':response.message.content,'thinking':response.message.thinking or '',
                'timing':timing,'done_reason':response.done_reason}
        if not response.done or response.done_reason!='stop':
            return dict(result,status='error',error='incomplete_or_truncated_response')
        actual=response.prompt_eval_count
        if actual is not None and (actual+OPTIONS['num_predict']>OPTIONS['num_ctx'] or actual<expected-256):
            return dict(result,status='error',error='possible_input_truncation')
        try:
            content=json.loads(response.message.content)
            if self.mode['evidence_first']:
                result['raw_key_order']=list(content)
                if list(content)!=['evidence','current_intent','categories']:
                    return dict(result,status='error',error='evidence_generation_order_wrong')
                answer=EvidenceResult.model_validate(content)
                result['answer']=answer.model_dump()
                result['quote_checks']=check_quotes([v.model_dump() for v in answer.evidence],subject,body)
            else:
                answer=Result.model_validate(content);result['answer']=answer.model_dump()
        except (ValueError,TypeError):
            return dict(result,status='error',error='invalid_model_output')
        if not self.mode['think'] and result['thinking']:
            return dict(result,status='error',error='unexpected_thinking_output')
        result['thinking_emitted']=bool(result['thinking'])
        result['others_mixed_with_specific']=('11' in answer.categories and len(answer.categories)>1)
        return dict(result,status='ok',categories=answer.categories)

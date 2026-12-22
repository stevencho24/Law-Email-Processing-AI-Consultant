"""Same local Qwen/settings as V3-B; schema validation never rewrites categories."""
import json
import time

from classify import hash_text
from prototype_v3.classifier import V3Classifier,OPTIONS
from prototype_v4.contract import Switches,make_contract,BASE


class V4Classifier:
    def __init__(self,flags=Switches(),*,client=None,budget=None):
        self.parent=V3Classifier('B',client=client,budget=budget)
        self.client=self.parent.client;self.budget=self.parent.budget;self.flags=flags
        self.system,self.output_model,changes=make_contract(flags)
        self.schema=self.output_model.model_json_schema()
        self.config={**self.parent.config,'variant':'V4','think':False,'switches':flags.to_dict(),
                     'system_sha256':hash_text(self.system),'schema_sha256':hash_text(json.dumps(self.schema,sort_keys=True)),
                     'baseline_manifest_sha256':hash_text((BASE/'manifest.json').read_text()),
                     'baseline_system_sha256':hash_text((BASE/'system_prompt_snapshot.md').read_text()),
                     'contract_changes':changes,'evidence_instruction':'See exact saved system_prompt_snapshot.md',
                     'uncertainty_policy':'Others plus review flag; user clarified initial residual-only proposal' if flags.review_flag else 'same_as_V3_B'}

    def messages(self,email):
        return [{'role':'system','content':self.system},
                {'role':'user','content':json.dumps(email,ensure_ascii=False)}]

    def count(self,email):
        return len(self.budget.tokenizer.apply_chat_template(self.messages(email),tokenize=True,add_generation_prompt=True,enable_thinking=False))

    def preflight(self):
        runtime=self.parent.preflight()
        baseline=json.loads((BASE/'manifest.json').read_text())['configuration']
        for k in ('model','model_digest','ollama_version','template_sha256','tokenizer','options','keep_alive','concurrency','stream'):
            if runtime[k]!=baseline[k]:raise ValueError('V3-B invariant changed: '+k)
        self.config.update({k:runtime[k] for k in ('model_digest','ollama_version','template_sha256','capabilities')})
        return self.config

    def predict(self,email):
        expected=self.count(email)
        if expected+OPTIONS['num_predict']+256>OPTIONS['num_ctx']:
            return {'status':'error','error':'context_budget_exceeded'}
        start=time.perf_counter()
        response=self.client.chat(model=self.config['model'],messages=self.messages(email),format=self.schema,
                                  think=False,stream=False,options=dict(OPTIONS),keep_alive='10m')
        raw=response.model_dump()
        result={'raw_content':response.message.content,'thinking':response.message.thinking or '',
                'done_reason':response.done_reason,'timing':{'wall_seconds':time.perf_counter()-start,
                    'estimated_prompt_tokens':expected,**{k:raw.get(k) for k in ('load_duration','prompt_eval_count',
                    'prompt_eval_duration','eval_count','eval_duration','total_duration')}}}
        if not response.done or response.done_reason!='stop':return dict(result,status='error',error='incomplete_or_truncated_response')
        actual=response.prompt_eval_count
        if actual is not None and (actual+OPTIONS['num_predict']>OPTIONS['num_ctx'] or actual<expected-256):
            return dict(result,status='error',error='possible_input_truncation')
        if result['thinking']:return dict(result,status='error',error='unexpected_thinking_output')
        try:
            answer=json.loads(response.message.content)
            result['raw_key_order']=list(answer)
            if list(answer)!=list(self.output_model.model_fields):return dict(result,status='error',error='evidence_generation_order_wrong')
            parsed=self.output_model.model_validate(answer)
        except (ValueError,TypeError):return dict(result,status='error',error='invalid_model_output')
        checks=[]
        for item in answer['evidence']:
            source=item['source']
            if self.flags.thread_context:value=email[source]
            else:value=email['subject'] if source=='subject' else email['body']
            text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
            position=text.find(item['quote'])
            checks.append({**item,'verbatim':position>=0,'offset':position if position>=0 else None,
                           'temporal_scope_verified':False if source=='current_body' and (not self.flags.thread_context or email['thread_separation']['uncertain']) else None})
        return dict(result,status='ok',answer=parsed.model_dump(),categories=parsed.categories,quote_checks=checks)

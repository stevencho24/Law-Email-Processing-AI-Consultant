"""Five independently configurable changes; all-off reproduces frozen V3-B."""
from dataclasses import asdict,dataclass
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel,ConfigDict,Field,create_model,field_validator,model_validator

from classify import Category,hash_text
from prototype_v3.classifier import EvidenceResult

METHOD=Path(__file__).resolve().parents[1]
BASE=METHOD/'results/prototype-v3-dev149/B'


@dataclass(frozen=True)
class Switches:
    action_focus:bool=True
    instruction_status:bool=True
    thread_context:bool=True
    responsible_party:bool=True
    review_flag:bool=True

    @property
    def structured(self):return self.action_focus or self.instruction_status or self.responsible_party

    def to_dict(self):return asdict(self)


STATUSES=Literal['currently_requested','conditionally_authorized','planned','awaiting_authorization','completed','cancelled','context_only']
TOPIC='Distinguish the action that the sender is requesting from the subject matter, referenced service, and broader objective of that action. Classify the requested action itself, not the activity being discussed. The presence of category-related terminology does not establish that the sender is requesting that service.'
TEMPORAL='Distinguish currently requested work from the eventual objective, subsequent workflow steps, and previously completed activities. Do not assign categories to future or anticipated work unless the current message explicitly requests or conditionally authorizes that work. Do not infer additional instructions from the normal sequence of a patent prosecution workflow.'
HISTORY='The current body is the primary source of current requested actions. The subject and quoted history may resolve references, establish application lifecycle, and explain context, but must not independently introduce current tasks. Explicit cancellations, changes, or superseding instructions in the current body take precedence over previous instructions.'
ACTOR='The receiving organization is the organization whose incoming tasks are being classified. Distinguish actions requested of the receiving organization from actions undertaken by the sender or requested of other parties. Do not classify another party\'s responsibilities as work requested of the receiving organization.'
# The user's follow-up explicitly overrides the initially requested residual-only
# uncertainty policy: uncertain outputs still go to Others, with a review flag.
REVIEW='Class 11 is used when the understood current message contains no eligible requested actions belonging to Classes 01–10. If the classification is uncertain or information is insufficient, also return only "11", set requires_review to true, and explain the uncertainty in review_reason. Do not assign Class 11 alongside another category. For an understood residual classification without uncertainty, set requires_review to false and review_reason to null.'


class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class Categories(Strict):
    @field_validator('categories',check_fields=False)
    @classmethod
    def unique(cls,value):
        if len(value)!=len(set(value)):raise ValueError('Duplicate categories')
        return sorted(value)


class Reviewed(Categories):
    @model_validator(mode='after')
    def consistency(self):
        if '11' in self.categories and len(self.categories)!=1:raise ValueError('Others must be exclusive')
        if self.requires_review:
            if self.categories!=['11'] or not self.review_reason or not self.review_reason.strip():
                raise ValueError('Review requires only Others and an explanation')
        elif self.review_reason is not None:raise ValueError('No review requires a null reason')
        return self


def output_model(flags):
    if not any(flags.to_dict().values()):return EvidenceResult
    source=Literal['subject','current_body','quoted_history','sender','recipients','attachments'] if flags.thread_context else Literal['subject','current_body','quoted_history']
    evidence=create_model('V4Evidence',__base__=Strict,source=(source,...),quote=(str,Field(min_length=1,max_length=200)))
    fields={'evidence':(list[evidence],Field(min_length=1,max_length=4))}
    if flags.structured:
        action={'requested_action':(str,Field(min_length=1,max_length=400))}
        if flags.action_focus:action.update(action_type=(str,Field(min_length=1)),referenced_service=(str|None,...))
        if flags.instruction_status:action['instruction_status']=(STATUSES,...)
        if flags.responsible_party:action.update(responsible_actor=(str,Field(min_length=1)),request_recipient=(str,Field(min_length=1)))
        record=create_model('V4Action',__base__=Strict,**action)
        fields['actions']=(list[record],...)
    else:fields['current_intent']=(str,Field(min_length=1,max_length=400))
    fields['categories']=(list[Category],Field(min_length=1,max_length=11))
    if flags.review_flag:fields.update(requires_review=(bool,...),review_reason=(str|None,...))
    return create_model('V4Result',__base__=Reviewed if flags.review_flag else Categories,**fields)


def make_contract(flags):
    config=json.loads((BASE/'manifest.json').read_text())['configuration']
    snapshot=(BASE/'system_prompt_snapshot.md').read_text()
    assert hash_text(snapshot)==config['system_sha256']
    prefix,sep,old_schema=snapshot.rpartition('\n\nOutput schema:\n');assert sep
    assert json.loads(old_schema)==json.loads((BASE/'schema.json').read_text())
    if not any(flags.to_dict().values()):return snapshot,EvidenceResult,{'handbook_changed':False}
    instructions,sep,rest=prefix.partition('# Patent-email category context');assert sep
    handbook=sep+rest
    old='Identify all categories supported by the current request in the subject and body; use quoted history only to interpret that request.'
    if flags.action_focus:
        replacement=TOPIC+'\nBase classification primarily on requested_action and action_type.'
        if not flags.thread_context:replacement+='\nUse quoted history only to interpret the current request.'
        instructions=instructions.replace(old,replacement)
    elif flags.thread_context:
        instructions=instructions.replace(old,'Identify all categories supported by the current request in the subject and current_body.')
    if flags.thread_context:
        instructions=instructions.replace('Include a short subject quote and a short current-body quote when available. Use quoted history only when needed to interpret the current request, and identify it as quoted_history.',
            'Include a short subject quote and a short current_body quote when available. Evidence must name its actual input source field: subject, current_body, quoted_history, sender, recipients, or attachments. Attachment data contains only names/types, not document contents.')
        instructions=instructions.replace("The subject helps frame intent but may be stale. If it conflicts with the current body's request, prioritize the current request. A topic mentioned in the subject/history does not by itself request that service.",
            HISTORY+'\nThread separation is performed before inference. The thread_separation uncertainty indicator describes heuristic boundary reliability; missing metadata is unknown, not evidence of absence.')
    if flags.structured:
        instructions=instructions.replace('then identify the current intent','then identify individual actions')
        old='Describe current_intent in one concise sentence: requested action, target application, filing stage and who must act when relevant. Mark missing facts as unknown rather than inventing them.'
        new='Represent individual actions in actions. Describe each requested_action concisely, including the target application and filing stage when relevant. Mark missing facts as unknown rather than inventing them.'
        if not flags.responsible_party:new+=' Identify who must act when relevant.'
        if flags.action_focus:new+=' For each action, separately state action_type and referenced_service; use null when no referenced service can be established.'
        if flags.instruction_status:new+=' For each action, identify instruction_status as currently_requested, conditionally_authorized, planned, awaiting_authorization, completed, cancelled, or context_only.\n'+TEMPORAL
        if flags.responsible_party:new+=' For every action provide responsible_actor (the person or organization expected to perform it) and request_recipient (the addressee of the sender\'s action request), using "unknown" when either cannot be established.\n'+ACTOR
        instructions=instructions.replace(old,new)
    if flags.review_flag:
        old='If you are unsure of the classification or no specific category fits, return only "11" (Others).'
        assert old in instructions;instructions=instructions.replace(old,REVIEW)
        old='This category also serves as the fallback when the classifier is unsure of the classification.'
        assert old in handbook;handbook=handbook.replace(old,'Uncertain classifications also return only 11, with requires_review=true and an explanation; understood residual cases do not require that flag.')
    model=output_model(flags)
    old='Generate JSON fields in exactly this order: evidence, current_intent, categories.'
    order=', '.join(model.model_fields)
    assert old in instructions;instructions=instructions.replace(old,'Generate JSON fields in exactly this order: '+order+'.')
    # No category handbook edits except the explicitly approved class-11 change.
    original=(sep+rest)
    assert handbook.split('## 11 — Others')[0]==original.split('## 11 — Others')[0]
    system=instructions+handbook+'\n\nOutput schema:\n'+json.dumps(model.model_json_schema(),sort_keys=False)
    return system,model,{'handbook_changed':flags.review_flag,'handbook_01_through_10_sha256':hash_text(handbook.split('## 11 — Others')[0]),
                         'class11_policy':'residual_or_uncertain_with_review_flag' if flags.review_flag else 'unchanged_V3_B',
                         'schema_dependency':'Action records shared when any of changes 1/2/4 is enabled; only that switch\'s own fields/instructions are added.'}

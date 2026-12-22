"""Workbook-defined, versioned contracts. No default workbook or invented fields."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

ROOT = Path(__file__).resolve().parents[2]
AUTHORITATIVE_WORKBOOK = ROOT / 'Copy of Email Category Data Fields - simplified.xlsx'

# One shared glossary; field sets/layout still come exclusively from the workbook.
FIELD_CONTEXT = {
    'filing_type':'Kind of new application the sender authorizes preparing or filing.',
    'title_of_invention':'Title explicitly associated with this patent matter.',
    'applicant_names':'Legal names of the applicants for this application.',
    'applicant_address_and_country':'Address and country explicitly associated with the applicant.',
    'inventor_names':'People identified as inventors of this invention.',
    'inventor_residence_and_mailing_address':'Residence and mailing address associated with each inventor.',
    'foreign_priority_application_number':'Earlier foreign application whose priority is claimed.',
    'foreign_priority_country':'Jurisdiction of the earlier priority application.',
    'foreign_priority_filing_date':'Filing date of the earlier priority application.',
    'priority_deadline_12_months':'Explicitly stated priority filing deadline; never calculate it.',
    'parent_application_number_domestic_benefit':'Parent application identified for domestic benefit.',
    'parent_filing_date_and_status':'Filing date and procedural status of that parent.',
    'pct_application_number_and_filing_date':'International PCT application identifier and its filing date.',
    '30_month_national_stage_deadline':'Explicitly stated national-stage entry deadline; never calculate it.',
    'client_requested_filing_date':'Date the client explicitly requests for the filing now being discussed.',
    'source_documents_received':'Names/types of invention or filing materials expressly supplied.',
    'source_language_translation_needed':'Language of the supplied materials and explicit translation requirement.',
    'number_of_claims_total_independent':'Stated total and independent claim counts for this application.',
    'number_of_drawing_sheets_spec_pages':'Stated drawing-sheet and specification-page counts.',
    'entity_status':'Explicitly identified patent-fee entity status.',
    'nonpublication_request':'Whether the sender expressly requests nonpublication.',
    'track_one_or_other_acceleration_requested':'Explicit request for prioritized or accelerated handling.',
    'pph_intended':'Whether PPH treatment is expressly intended for this application.',
    'priority_document_handling':'Instructions for obtaining, submitting or accessing priority documents.',
    'assignment_declaration_to_follow':'Statement that an assignment or declaration will be provided later.',
    'related_applications_filed_together':'Other applications expressly requested to be filed with this one.',
    'special_instructions':'Additional explicit instructions relevant to preparing or filing this application.',
    'client_reference_no':'Client-side docket/reference identifier for this matter.',
    'agent_reference_no':'Agent-side docket/reference identifier for this matter.',
    'das_access_code':'Explicit DAS/access code used to retrieve the priority document.',
    'draft_version_reviewed':'Which draft/version the comments refer to.',
    'parts_revised':'Sections, claims, drawings or other parts expressly changed.',
    'form_of_comments':'How revisions/comments were supplied, such as tracked changes or a marked draft.',
    'revised_files_attached':'Names/types of revised files expressly attached.',
    'approval_status':'Whether the current draft has been approved, rejected or awaits approval.',
    'filing_authorization':'Whether the sender explicitly authorizes filing the application.',
    'requested_date_for_next_draft':'Explicit date requested for the next revised draft.',
    'filing_deadline_reconfirmed':'Filing deadline expressly reconfirmed in the correspondence.',
    'title_change':'Requested revision to the invention title.',
    'applicant_inventor_changes':'Requested changes to applicant or inventor information.',
    'revised_claim_count_total_independent':'Stated total/independent claim counts after revision.',
    'reviewer':'Person or organization identified as reviewing the draft.',
    'document_types':'Types of patent-related legal/formal documents supplied or requested.',
    'matter_identified':'Application, patent or docket explicitly identified for the documents.',
    'executed':'Whether execution/signing is explicitly established; do not infer signature validity.',
    'execution_dates':'Explicit dates when the documents were signed/executed.',
    'signatories':'People explicitly identified as signing the documents.',
    'signature_form':'Stated form of signature, such as electronic or handwritten.',
    'assignors_assignee':'Parties explicitly transferring and receiving the rights.',
    'recordation_requested':'Whether recording the supplied document is explicitly requested.',
    'title_on_document_matches':'Whether correspondence explicitly confirms or disputes the document title match.',
    'due_date_for_submission':'Explicit deadline for submitting the requested legal/formal documents.',
    'corrections_needed':'Document corrections explicitly requested or identified.',
    'verification_of_translation_recd':'Whether a verification of translation has explicitly been received.',
    'request_type':'Shared three-sentence brief describing the email and work requested of the recipient.',
    'filing_date_of_the_u_s_application':'Filing date explicitly associated with the target US application.',
    'examination_status':'Explicitly stated examination stage of the target application.',
    'pph_earlier_office_and_application_number':'Earlier patent office and application expressly identified for the PPH request.',
    'pph_allowable_claims_and_date_of_office_action':'Claims identified as allowable and the associated office-action date.',
    'pph_translation_needed':'Whether translation is explicitly required for the PPH materials.',
    'track_one_timing':'Requested timing for the Track One request.',
    'preliminary_amendment_content':'Name of the file containing the preliminary amendment.',
    'fee_authorization':'Whether the sender explicitly authorizes payment of the relevant fees.',
    'supporting_documents_attached':'Names/types of attached documents supporting the requested action.',
    'reference_type':'Kind of IDS reference, such as a patent publication or non-patent literature.',
    'reference_number_and_kind_code':'Publication/reference identifier and stated kind code for the cited reference.',
    'reference_date':'Explicit publication or other identifying date of the cited reference.',
    'patentee_first_named_inventor_or_author':'Patentee, first inventor or author associated with the cited reference.',
    'source_of_references':'Where the IDS references originated, such as a counterpart search report.',
    'foreign_action_office_application_number_and_mailing_date':'Foreign office, counterpart application and mailing date of the action supplying references.',
    'date_first_cited_in_any_counterpart':'Explicit date the reference was first cited in a counterpart proceeding.',
    '3_month_safe_harbor_deadline':'Explicitly stated IDS safe-harbor deadline; never calculate it.',
    'copies_attached':'Whether copies of the cited references are expressly supplied.',
    'english_translation_or_abstract':'Supplied or requested English translation/abstract of a cited reference.',
    'prosecution_stage':'Explicit prosecution stage of the application receiving the IDS.',
    'family_members_to_cross_cite':'Related applications expressly identified for cross-citation.',
    'action_type':'Type of office action or official communication to which a response is requested.',
    'action_mailing_date':'Explicit mailing date of the action being answered.',
    'response_due_date_shortened_period':'Explicit shortened-period response due date; never calculate it.',
    'final_6_month_date':'Explicit final response deadline; never calculate it.',
    'client_input_level':'Extent of response instructions, amendments or arguments supplied by the client.',
    'instruction_course_of_action':'Response strategy or action expressly requested by the sender.',
    'restriction_elected_group_or_species':'Group or species expressly elected for a restriction response.',
    'restriction_with_or_without_traverse':'Explicit instruction whether to traverse the restriction.',
    'claim_amendments_provided':'Whether claim amendments are supplied for the response.',
    'arguments_provided':'Whether substantive response arguments are supplied.',
    'extension_of_time_authorized':'Whether an extension and its associated fees are expressly authorized.',
    'interview_requested':'Whether an examiner interview is expressly requested.',
    'continuation_or_divisional_to_file':'Explicit instruction to file a continuation or divisional.',
    'ids_to_file_with_response':'Explicit instruction to submit an IDS with the response.',
    'notice_of_allowance_mailing_date':'Mailing date of the Notice of Allowance for the target application.',
    'issue_fee_due_date':'Explicit deadline for payment of the issue fee; never calculate it.',
    'instruction':'Current instruction concerning allowance, issue-fee payment or issuance.',
    'continuation_to_be_filed_before_issue':'Explicit instruction to file a continuation before issuance.',
    'continuation_claims_or_scope':'Claims or subject-matter scope expressly specified for the continuation.',
    'post_allowance_ids_qpids':'Post-allowance IDS/QPIDS action expressly requested.',
    'amendment_after_allowance_rule_312':'Post-allowance amendment expressly supplied or requested.',
    'assignee_to_print_on_patent':'Assignee expressly requested to appear on the issued patent.',
    'entity_status_confirmation':'Confirmation of the fee entity status relevant to issue-fee payment.',
    'applicant_inventor_corrections':'Applicant or inventor corrections expressly requested before issuance.',
    'client_requested_payment_date':'Date the client expressly requests for paying the issue fee.',
    'inquiry_type':'Nature of the invoice/payment/billing inquiry.',
    'invoice_numbers':'Identifiers of the invoices being discussed.',
    'invoice_dates':'Dates explicitly associated with those invoices.',
    'amount_and_currency':'Explicit monetary amounts and their currencies.',
    'payment_date':'Date payment was made or is expressly scheduled.',
    'payment_method_and_reference':'Stated payment method and transaction/remittance reference.',
    'matters_referenced':'Patent matters or docket identifiers explicitly linked to this billing inquiry.',
    'po_number':'Purchase-order identifier linked to the billing matter.',
    'billing_contact_bill_to_entity':'Person/contact and legal entity explicitly designated for billing.',
    'requested_reply_date':'Date by which the sender explicitly requests a reply.',
}

# Optional ablation: keep the original glossary above byte-identical for controls.
FIELD_CONTEXT_SCOPE = ('Use facts established for the application, entity, document, action and time named by each field. '
                       'Do not transfer facts from related items without evidence establishing the required connection.')
FIELD_CONTEXT_REFINED = {
    'filing_type':'Explicit application type of the target filing. Foreign priority alone does not establish a continuation, PCT entry or other filing subtype.',
    'matter_identified':'Identify the matter to which the requested documents belong. A related priority/parent number may explain the relationship but is not the target application number.',
    'filing_date_of_the_u_s_application':'Explicit filing date of the target US application; exclude dates of priority/parent applications, document execution and correspondence.',
    'priority_deadline_12_months':'An explicitly identified priority filing deadline; exclude public-disclosure/grace-period, draft and other deadlines. Never calculate it from a priority date.',
    'client_requested_filing_date':'Date explicitly requested for the current filing, including a stated by/before date; retain that qualifier in interpretation. Exclude deadlines for other tasks and never calculate a substitute date.',
    'draft_version_reviewed':'Explicit version or date identifying the draft being reviewed. A matter number, document type or correspondence date alone does not identify its version.',
    'parts_revised':'Parts explicitly requested to be revised or explicitly already revised. State requested/completed in interpretation; do not infer changes to other parts.',
    'form_of_comments':'Format of substantive comments actually supplied for this draft. An ordinary request email, original draft or request for future comments does not establish their supplied form.',
    'revised_files_attached':'Revised files actually supplied as attachments for this revision. Original drafts, requested future revisions and download links alone do not establish attached revised files.',
    'filing_authorization':'An unambiguous instruction or permission to file the target application qualifies without the word authorize. Filing intent, preparation/review requests or pending approval alone do not. Explicit refusal supports false; unknown is null.',
    'requested_date_for_next_draft':'Explicit date for delivery of the next draft/revisions, not an application filing, priority or document-signing deadline.',
    'filing_deadline_reconfirmed':'Explicit filing deadline for the target application, not a draft-delivery or ancillary-document deadline. Preserve its stated context; never calculate it.',
    'title_change':'An explicitly requested change to the invention title; merely stating the existing title is not a requested change.',
    'reviewer':'Party explicitly linked to reviewing this draft, including a direct review request. Sender identity, signature or recipient addressing alone does not establish the role.',
    'due_date_for_submission':'Explicit deadline for submitting the legal/formal documents in this category. A claims/draft, application-filing or unrelated task deadline cannot be transferred to these documents.',
    'reference_number_and_kind_code':'Identifier and stated kind code of the cited reference, not the target application, a family member or a docket number. Keep distinct references separate.',
    'reference_date':'Explicit identifying date of this cited reference, with its date type established; do not substitute the target application, priority, action or correspondence date.',
    'patentee_first_named_inventor_or_author':'Patentee, first inventor or author explicitly associated with this cited reference, not the target applicant, sender or unrelated reference.',
    'foreign_action_office_application_number_and_mailing_date':'Office, application and mailing date explicitly linked to the foreign action supplying references; do not borrow them from the target US case or a reference publication.',
    'date_first_cited_in_any_counterpart':'Explicit first-citation date for this reference in a counterpart; an action date alone does not establish it was the first citation.',
    '3_month_safe_harbor_deadline':'Explicitly identified IDS safe-harbor deadline; an action/publication date is not this deadline. Never calculate it.',
    'copies_attached':'Whether copies of this cited reference are actually supplied, including an available archive member. Mentioning or requesting a copy does not establish receipt; unknown is null.',
    'prosecution_stage':'Explicit stage of the application receiving the IDS, not the stage of a cited patent or foreign counterpart.',
    'action_mailing_date':'Explicit mailing date of the action being answered, not the email, amendment, priority or another action date.',
    'response_due_date_shortened_period':'Explicit shortened-period due date for this action response. Other task dates are not substitutes; never calculate it.',
    'final_6_month_date':'Explicit final six-month deadline for this action response, not a shortened-period or unrelated deadline. Never calculate it.',
    'extension_of_time_authorized':'Explicit permission/instruction for an extension and its fees for this response. A possible extension or approaching deadline is not authorization; unknown is null.',
    'claim_amendments_provided':'Whether claim-amendment content is actually supplied and linked to this response. Requesting preparation or mentioning unavailable amendments alone does not establish supplied content.',
    'arguments_provided':'Whether substantive argument content is supplied for this response. A request to develop arguments or a bare reference to arguments is insufficient.',
    'notice_of_allowance_mailing_date':'Explicit mailing date of the target application\'s Notice of Allowance, not the email, fee deadline or another application\'s notice date.',
    'issue_fee_due_date':'Explicit issue-fee deadline for the target application. Do not substitute notice/email dates or calculate a deadline.',
    'client_requested_payment_date':'Explicit date requested for issue-fee payment; a request to pay before an unspecified due date supplies no date. Exclude unrelated payments and correspondence dates.',
    'continuation_to_be_filed_before_issue':'Explicit instruction for or against filing a continuation before issuance. Allowance or a normal workflow does not imply a continuation instruction; unknown is null.',
    'entity_status_confirmation':'Explicit fee-entity status confirmation for this target application. Status of an applicant elsewhere, an unconfirmed option or a generic fee discussion is insufficient.',
    'assignee_to_print_on_patent':'Assignee explicitly designated to appear on this issued patent. An applicant/assignee name elsewhere does not alone establish a printing instruction.',
    'invoice_numbers':'Invoice identifiers explicitly linked to the transaction being discussed. Exclude application, docket, purchase-order and unrelated historical invoice identifiers.',
    'invoice_dates':'Dates explicitly identified as dates of the relevant invoices, not email, service, payment or unrelated invoice dates.',
    'amount_and_currency':'Amounts and currencies explicitly linked to the relevant invoice/payment. Estimates, fee schedules and unrelated historical amounts are not final invoice/payment amounts.',
    'payment_date':'Date payment is explicitly made or scheduled for the relevant transaction; state its status. An invoice request/date or unrelated historical payment does not establish this date.',
    'payment_method_and_reference':'Method and transaction/remittance reference explicitly linked to the relevant payment, not generic bank instructions, a docket or an invoice number alone.',
    'billing_contact_bill_to_entity':'Person/contact and entity explicitly designated for this billing transaction. Sender signatures, applicant identities and generic correspondence addresses alone are insufficient.',
    'requested_reply_date':'Explicit reply deadline for this billing inquiry. Do not substitute filing, invoice-payment or unrelated task deadlines.',
}


class SourceRef(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    source_id: str
    block_id: str


class SimpleCandidate(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    value: str | bool | int | float | list[str] | None
    sources: list[SourceRef]


class SimpleField(BaseModel):
    # Standalone: inheriting SimpleCandidate would force value ahead of sources.
    model_config = ConfigDict(extra='forbid', strict=True)
    sources: list[SourceRef]
    interpretation: str
    value: str | bool | int | float | list[str] | None
    alternatives: list[SimpleCandidate]


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Evidence(Strict):
    source_id: str
    block_id: str
    quote: str = Field(min_length=1)
    page: int | None = None
    cell: str | None = None
    source_path: str | None = None


class Candidate(Strict):
    value: str | bool | int | float | list[str]
    raw_text: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)


class Cell(Strict):
    value: str | bool | int | float | list[str] | None
    raw_text: str | None
    status: Literal['found', 'missing', 'ambiguous', 'conflict', 'unreadable', 'not_applicable']
    evidence: list[Evidence]
    candidates: list[Candidate]

    @model_validator(mode='after')
    def consistent(self):
        if self.status == 'found':
            if self.value is None or not self.raw_text or not self.evidence:
                raise ValueError('Found values require raw text and evidence')
        elif self.value is not None:
            raise ValueError('Unresolved fields must have a null canonical value')
        if self.status == 'conflict' and len(self.candidates) < 2:
            raise ValueError('Conflict requires alternative candidates')
        if self.status in ('missing', 'not_applicable') and (self.evidence or self.raw_text or self.candidates):
            raise ValueError('Absent values cannot carry invented evidence or alternatives')
        return self


def missing(status='missing'):
    return dict(value=None, raw_text=None, status=status, evidence=[], candidates=[])


@dataclass(frozen=True)
class Definition:
    key: str
    label: str
    format: str
    sheet: str
    row: int
    kind: str
    notes: str = ''


def kind_for(format):
    text = format.strip().lower()
    if text == 'yes/no': return 'boolean'
    if text == 'yyyy-mm-dd': return 'date'
    if text.startswith('list') or text == 'category list': return 'list'
    return 'text'  # Composite formats/identifiers are retained without inventing subfields.


def field_name(label):
    """Readable JSON keys; workbook row/sheet coordinates remain separate metadata."""
    text = re.sub(r'\(s\)', 's', label.lower()).replace("'", '')
    name = re.sub(r'[^\w]+', '_', text, flags=re.UNICODE).strip('_')
    if not name: raise ValueError('Field label has no usable name: '+label)
    return name


@lru_cache(maxsize=8)
def typed_cell(kind):
    typ = {'boolean': bool, 'list': list[str], 'date': str, 'text': str}[kind]
    value = Field(..., pattern=r'^\d{4}-\d{2}-\d{2}$') if kind == 'date' else Field(...)
    return create_model('Cell_' + kind, __base__=Cell, value=(typ | None, value))


class Registry:
    """An explicit workbook selection is mandatory; its SHA versions fields AND layout."""
    def __init__(self, workbook=AUTHORITATIVE_WORKBOOK, *, class11='review_only'):
        from openpyxl import load_workbook
        self.path = Path(workbook).resolve()
        self.digest = sha256(self.path.read_bytes()).hexdigest()
        self.version = 'excel-v1-' + self.digest[:16]
        self.class11 = class11
        self.fields = {}; self.sheets = {}; self.common = []; self.warnings = []
        book = load_workbook(self.path, data_only=False)
        for sheet in book:
            match = re.match(r'^(\d{1,2})\s', sheet.title)
            if not match: continue
            category = int(match[1])
            if not 0 <= category <= 10: continue
            definitions = []
            for row in range(5, sheet.max_row + 1):
                label, format = sheet.cell(row, 1).value, sheet.cell(row, 2).value
                if not label: continue
                if not isinstance(label, str) or not isinstance(format, str):
                    raise ValueError(f'Unresolved field definition at {sheet.title}!A{row}:B{row}')
                notes = str(sheet.cell(row, 4).value or '')
                definitions.append(Definition(field_name(label), label, format, sheet.title,
                                              row, kind_for(format), notes))
            if category == 0: self.common = definitions
            else:
                self.fields[f'{category:02d}'] = definitions
                self.sheets[f'{category:02d}'] = sheet.title
        book.close()
        for category, definitions in self.fields.items():
            keys = [d.key for d in self.common + definitions]
            if len(keys) != len(set(keys)):
                raise ValueError('Ambiguous field labels in category '+category+'; use distinct descriptive workbook labels')
        if set(self.fields) != {f'{i:02d}' for i in range(1, 11)}:
            raise ValueError('Workbook must define categories 01–10')
        if class11 not in ('unresolved', 'review_only'):
            raise ValueError('Class 11 supports only explicit review_only authorization or unresolved')
        self.warnings += ['Field requiredness/criticality is not defined by these workbooks; no mandatory factual values invented.',
                          'Category descriptions in the workbook do not replace the frozen classifier handbook.',
                          'Composite formats remain text; examples are never extraction defaults.']
        contract = {'cells': {k: typed_cell(k).model_json_schema() for k in ('text', 'date', 'list', 'boolean')},
                    'definitions': {c: [asdict(d) for d in ds] for c, ds in self.fields.items()},
                    'common': [asdict(d) for d in self.common], 'class11': class11,
                    'request_type':'shared_three_sentence_email_brief_v1'}
        self.contract_digest = sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        self.version += '-' + self.contract_digest[:8]

    def definitions(self, category):
        if category == '11':
            if self.class11 == 'unresolved':
                raise ValueError('Class 11 fields unresolved: explicitly authorize --class11 review_only or supply a revised workbook')
            return []  # operational review sheet only; no patent-field model call
        return self.common + self.fields[category]

    def model(self, category):
        definitions = self.definitions(category)
        fields_model = create_model('Fields_' + category, __base__=Strict, **{
            d.key: (Cell if d.key=='request_type' else typed_cell(d.kind), Field(description=d.label + '; workbook format: ' + d.format))
            for d in definitions})
        record = create_model('Record_' + category, __base__=Strict,
                              matter_ref=(typed_cell('text') | None, ...),
                              record_ref=(typed_cell('text') | None, ...), fields=(fields_model, ...))
        return create_model('Extraction_' + category, __base__=Strict, records=(list[record], ...))

    def generation_model(self, category):
        fields = {}
        for d in self.definitions(category):
            if d.key == 'request_type': continue
            typ = {'text':str,'date':str,'list':list[str],'boolean':bool}[d.kind]
            fields[d.key] = (create_model('Value_'+d.kind, __base__=SimpleField, value=(typ|None,...)),...)
        values=create_model('Fields_'+category,__base__=Strict,**fields)
        record=create_model('Record_'+category,__base__=Strict,matter_ref=(SimpleCandidate|None,...),
                            record_ref=(SimpleCandidate|None,...),fields=(values,...))
        return create_model('Assignments_'+category,__base__=Strict,records=(list[record],...))

    def context(self, category, *, semantic_exclusions=False):
        """Central definitions, selected only for this category. No workbook examples."""
        lines=[FIELD_CONTEXT_SCOPE] if semantic_exclusions else []
        for d in self.definitions(category):
            if d.key=='request_type': continue
            if d.key not in FIELD_CONTEXT: raise ValueError('Missing semantic field context: '+d.key)
            definition=FIELD_CONTEXT_REFINED.get(d.key,FIELD_CONTEXT[d.key]) if semantic_exclusions else FIELD_CONTEXT[d.key]
            lines.append(f'{d.key} ({d.kind}): {definition}')
        return '\n'.join(lines)

    def snapshot(self):
        return {'schema_version': self.version, 'workbook': self.path.name, 'workbook_sha256': self.digest,
                'contract_sha256': self.contract_digest,
                'class11': self.class11, 'shared_metadata':{'request_type':'Three-sentence email/request brief for every category'},
                'common_fields': [asdict(d) for d in self.common],
                'categories': {c: {'sheet': self.sheets[c], 'fields': [asdict(d) for d in ds]}
                               for c, ds in self.fields.items()}, 'unresolved_decisions': self.warnings}


def categories(values):
    values = sorted(set(values))
    if not values or any(v not in {f'{i:02d}' for i in range(1, 12)} for v in values):
        raise ValueError('Expected category IDs 01–11')
    if '11' in values and len(values) != 1:
        raise ValueError('Class 11 is exclusively a residual fallback, never mixed with another category')
    return values

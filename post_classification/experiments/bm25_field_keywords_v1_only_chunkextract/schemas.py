"""Alternative retrieval glossary; reuse the authoritative extraction contracts.

Only the final component of a BM25 query changes. These phrases are vocabulary
expansions, not exact-phrase/proximity queries or instructions to an LLM. The
unchanged lexical scorer uses each distinct token once, so repetition is not a
weight. English and Korean are searchable with the existing tokenizer; adding
Han/kana-only synonyms would have no effect and is deliberately avoided.

No client names, actual identifiers, dates, answers, filenames, or per-case rules.
This broad glossary is versioned, not claimed to exhaust every possible wording.
"""
from post_classification.extraction.schemas import Registry, FIELD_CONTEXT
from post_classification.extraction.pipeline import category_handbook

VERSION = 'bm25-field-keywords-v1'

# Forms, labels, common correspondence wording, acronyms and Korean equivalents.
# Field sets, types, definitions and Excel layout still come from the original Registry.
FIELD_KEYWORDS = {
    'filing_type': ('filing type', 'new application', 'national phase', 'national stage', 'PCT entry', 'continuation', 'divisional', 'continuation in part', 'CIP', 'provisional', 'nonprovisional', 'direct filing', '출원 유형', '국내단계', '국내 단계', '계속출원', '분할출원', '가출원'),
    'title_of_invention': ('title of invention', 'invention title', 'title', 'entitled', '발명의 명칭', '발명 명칭', '발명명칭', '명칭'),
    'applicant_names': ('applicant', 'applicants', 'applicant name', 'name of applicant', 'applicant details', 'company name', '출원인', '출원인명', '출원인 성명', '출원인 명칭', '법인명'),
    'applicant_address_and_country': ('applicant address', 'address of applicant', 'address', 'country', 'nationality', 'postal code', 'zip code', 'domicile', '출원인 주소', '주소', '국가', '국적', '우편번호'),
    'inventor_names': ('inventor', 'inventors', 'inventor name', 'name of inventor', 'legal name of inventor', 'given name', 'family name', '발명자', '발명자명', '발명자 성명', '성명'),
    'inventor_residence_and_mailing_address': ('inventor address', 'residence', 'residence address', 'mailing address', 'residential address', 'city', 'country', 'postal code', '발명자 주소', '거주지', '거주국', '우편 주소', '우편번호'),
    'foreign_priority_application_number': ('priority data', 'priority application', 'priority number', 'priority no', 'foreign priority', 'earlier application', 'claim priority', '우선권', '우선권 번호', '기초출원', '우선권 주장번호', '우선권주장번호'),
    'foreign_priority_country': ('priority data', 'priority country', 'foreign priority', 'country of priority', 'priority claim', 'country', '우선권 국가', '우선권주장국', '기초출원 국가', '우선권', '국가'),
    'foreign_priority_filing_date': ('due date', 'priority data', 'priority date', 'priority filing date', 'earliest filing', 'foreign filing date', 'filing date', '우선일', '우선권 출원일', '기초출원일', '우선권주장일'),
    'priority_deadline_12_months': ('priority deadline', 'priority due date', 'Paris convention', 'Paris deadline', '12 month', 'twelve month', 'priority expires', '우선권 기한', '우선권 주장기한', '파리조약', '조약우선권', '12개월'),
    'parent_application_number_domestic_benefit': ('parent application', 'parent serial number', 'domestic benefit', 'benefit claim', 'continuation of', 'divisional of', 'related application data', '모출원', '원출원', '계속출원', '분할출원', '원출원번호'),
    'parent_filing_date_and_status': ('parent filing date', 'parent application', 'parent status', 'pending', 'abandoned', 'patented', 'continuation', '모출원 출원일', '원출원일', '원출원 상태', '계류', '포기', '등록'),
    'pct_application_number_and_filing_date': ('PCT', 'international application number', 'international filing date', 'PCT application', 'PCT number', '국제출원', '국제출원번호', '국제출원일', '국제 출원일'),
    '30_month_national_stage_deadline': ('national stage deadline', 'national phase deadline', '30 month', 'thirty month', 'entry deadline', '국내단계 진입기한', '국내단계', '국내 단계', '진입 기한', '30개월'),
    'client_requested_filing_date': ('file by', 'file before', 'filing requested', 'requested filing date', 'to be filed by', 'no later than', 'filing deadline', '출원 요청일', '출원 기한', '출원기한', '출원 희망일', '출원 예정일'),
    'source_documents_received': ('enclosed', 'enclosure', 'enclosures', 'attached', 'attachments', 'information sheet', 'order letter', 'IDS list', 'specification', 'drawings', 'claims', '첨부', '동봉', '출원 지시서', '정보시트', '명세서', '도면', '청구범위'),
    'source_language_translation_needed': ('language', 'translation', 'translate', 'translated', 'English version', 'Korean version', 'original language', '언어', '번역', '번역문', '영문', '국문', '한글'),
    'number_of_claims_total_independent': ('number of claims', 'total claims', 'independent claims', 'dependent claims', 'claim count', '청구항 수', '청구항수', '독립항', '종속항', '총 청구항'),
    'number_of_drawing_sheets_spec_pages': ('drawing sheets', 'number of drawings', 'specification pages', 'number of pages', 'sheet count', 'figures', '도면 매수', '도면 수', '도면수', '명세서 페이지', '쪽수'),
    'entity_status': ('entity status', 'large entity', 'small entity', 'micro entity', 'undiscounted', 'fee status', 'entity size', '대기업', '중소기업', '소기업', '소규모', '마이크로', '수수료 감면'),
    'nonpublication_request': ('nonpublication', 'non publication', 'nonpublication request', 'not publish', '비공개', '비공개 신청', '공개하지', '공개 금지'),
    'track_one_or_other_acceleration_requested': ('Track One', 'Track 1', 'prioritized examination', 'accelerated examination', 'expedited', 'special examination', '우선심사', '우선 심사', '신속심사', '신속 심사'),
    'pph_intended': ('PPH', 'patent prosecution highway', 'PPH request', 'PPH program', '특허심사하이웨이', '심사하이웨이', '우선심사'),
    'priority_document_handling': ('priority document', 'certified copy', 'certified priority', 'DAS', 'digital access service', 'PDX', 'access code', '우선권 증명서', '우선권서류', '우선권 증명', '전자적 교환', '접근코드'),
    'assignment_declaration_to_follow': ('assignment to follow', 'declaration to follow', 'will follow', 'provide later', 'forward separately', 'executed documents', '양도증', '선언서', '추후 송부', '추후 제출', '별도 송부'),
    'related_applications_filed_together': ('related applications', 'file together', 'simultaneously', 'co pending', 'companion application', 'same day', '관련 출원', '동시 출원', '동시출원', '함께 출원', '연계 출원'),
    'special_instructions': ('special instructions', 'remarks', 'instructions', 'please note', 'important', 'hold pending', 'do not file', 'keep pending', '특이사항', '특별 지시', '유의사항', '주의사항', '출원 보류', '지시사항'),
    'client_reference_no': ('client ref', 'client reference', 'client docket', 'our ref', 'our reference', 'applicant reference', 'customer reference', '고객 관리번호', '고객번호', '당소 관리번호', '당소번호', '귀사번호'),
    'agent_reference_no': ('agent ref', 'agent reference', 'agent docket', 'your ref', 'your reference', 'local agent reference', 'attorney docket', '귀소 관리번호', '귀소번호', '현지 대리인', '대리인 관리번호'),
    'das_access_code': ('DAS', 'DAS access code', 'access code', 'digital access service', 'priority document code', '접근코드', '접근 코드', '액세스 코드', '우선권 증명서'),
    'draft_version_reviewed': ('draft version', 'version', 'revision', 'revised draft', 'draft dated', 'marked draft', '초안', '수정본', '버전', '검토본', '개정본'),
    'parts_revised': ('revisions', 'revised', 'changes', 'amendments', 'corrections', 'claims', 'description', 'drawings', '수정사항', '수정 부분', '보정', '변경사항', '청구항', '도면'),
    'form_of_comments': ('comments', 'tracked changes', 'track changes', 'redline', 'marked up', 'mark up', 'clean version', 'annotations', '검토의견', '수정 표시', '변경 내용 추적', '코멘트', '대비표'),
    'revised_files_attached': ('revised file', 'revised files', 'revised draft', 'amended claims', 'corrected drawings', 'attached', 'enclosed', 'clean copy', '수정본 첨부', '수정파일', '보정서', '첨부', '교체 도면'),
    'approval_status': ('approved', 'approval', 'approve', 'acceptable', 'confirmed', 'pending approval', 'await approval', 'not approved', '승인', '승인 대기', '확정', '검토중', '동의'),
    'filing_authorization': ('please file', 'proceed with filing', 'authorized to file', 'authorize filing', 'go ahead', 'file the application', 'do not file', 'hold filing', '출원 진행', '출원 지시', '출원 승인', '출원 보류'),
    'requested_date_for_next_draft': ('next draft', 'revised draft by', 'draft deadline', 'send the draft', 'draft due', 'review deadline', '수정본 기한', '초안 송부', '초안 제출', '초안 마감', '검토 기한'),
    'filing_deadline_reconfirmed': ('filing deadline', 'filing due date', 'deadline remains', 'confirm deadline', 'file by', 'no later than', '출원기한', '출원 기한', '출원 마감', '기한 확인'),
    'title_change': ('title change', 'change the title', 'revised title', 'amend title', 'new title', '명칭 변경', '발명의 명칭 변경', '변경 명칭', '제목 수정'),
    'applicant_inventor_changes': ('change applicant', 'change inventor', 'add inventor', 'remove inventor', 'correct name', 'correct address', 'applicant correction', '출원인 변경', '발명자 변경', '발명자 추가', '성명 정정', '주소 변경'),
    'revised_claim_count_total_independent': ('revised claims', 'amended claims', 'total claims', 'independent claims', 'claim count', 'cancel claims', 'add claims', '보정 청구항', '청구항 수', '독립항', '청구항 삭제', '청구항 추가'),
    'reviewer': ('reviewed by', 'reviewer', 'reviewed', 'client comments', 'inventor comments', 'approval by', '검토자', '검토 담당자', '발명자 검토', '고객 검토', '검토의견'),
    'document_types': ('assignment', 'declaration', 'oath', 'power of attorney', 'POA', 'verification of translation', 'certificate', '양도증', '양도증서', '선언서', '위임장', '번역확인서', '증명서'),
    'matter_identified': ('application number', 'application no', 'serial number', 'patent number', 'docket', 'reference', '출원번호', '특허번호', '등록번호', '관리번호', '사건번호'),
    'executed': ('executed', 'signed', 'signature', 'unsigned', 'unexecuted', 'execution', '서명', '서명완료', '미서명', '날인', '서명본'),
    'execution_dates': ('execution date', 'date signed', 'signed on', 'date of signature', 'executed on', '서명일', '서명일자', '작성일', '날인일'),
    'signatories': ('signatory', 'signatories', 'signed by', 'signature of', 'declarant', 'assignor', '서명자', '서명인', '양도인', '선언인'),
    'signature_form': ('electronic signature', 'digital signature', 'handwritten', 'wet signature', 'wet ink', 'original signature', 'scan', '전자서명', '자필서명', '원본 서명', '스캔본'),
    'assignors_assignee': ('assignor', 'assignors', 'assignee', 'assignees', 'transferor', 'transferee', 'hereby assign', '양도인', '양수인', '권리 양도', '양도증'),
    'recordation_requested': ('recordation', 'record', 'recording', 'record the assignment', 'recordal', 'assignment recordation', 'EPAS', 'ETAS', '양도 등록', '양도증 등록', '등록 요청', '권리이전 등록'),
    'title_on_document_matches': ('title of invention', 'invention title', 'correct title', 'title matches', 'title discrepancy', '명칭', '발명의 명칭', '명칭 일치', '명칭 불일치'),
    'due_date_for_submission': ('submission deadline', 'due date', 'submit by', 'return by', 'documents by', 'no later than', '제출기한', '제출 기한', '송부기한', '서류 제출', '제출 마감'),
    'corrections_needed': ('correction', 'correct', 'defect', 'missing', 'incomplete', 'replace', 're execute', '정정', '수정', '누락', '보완', '재서명', '교체'),
    'verification_of_translation_recd': ('verification of translation', 'translation verification', 'translator declaration', 'translation certificate', 'certification of translation', '번역확인서', '번역 확인서', '번역 증명', '번역 인증'),
    'filing_date_of_the_u_s_application': ('US filing date', 'filing date', 'date filed', 'filed on', 'filing receipt', '미국 출원일', '미국출원일', '출원일자', '출원일'),
    'examination_status': ('examination status', 'pending', 'prosecution', 'first office action', 'final rejection', 'allowance', 'examination requested', '심사 상태', '심사중', '거절이유', '최후 거절', '등록결정'),
    'pph_earlier_office_and_application_number': ('PPH', 'earlier examination', 'earlier office', 'OEE', 'OFF', 'corresponding application', 'office of earlier examination', '선행심사청', '기초출원', '대응출원', '심사청'),
    'pph_allowable_claims_and_date_of_office_action': ('PPH', 'allowable claims', 'allowed claims', 'patentable claims', 'grant decision', 'claim correspondence', 'office action date', '특허가능 청구항', '허용 청구항', '등록결정', '청구항 대응표'),
    'pph_translation_needed': ('PPH', 'translation', 'translated claims', 'English translation', 'machine translation', '번역문', '청구항 번역', '영문 번역', '기계번역'),
    'track_one_timing': ('Track One', 'Track 1', 'prioritized examination', 'upon filing', 'with filing', 'RCE', '우선심사', '신속심사', '출원시', '동시 제출'),
    'preliminary_amendment_content': ('preliminary amendment', 'pre amendment', 'preliminary claim amendment', 'amended claims', '예비보정', '자진보정', '보정서', '청구항 보정'),
    'fee_authorization': ('authorize payment', 'fee authorization', 'pay the fee', 'payment authorized', 'charge our account', 'deposit account', '수수료 납부', '납부 지시', '비용 승인', '납부 승인'),
    'supporting_documents_attached': ('supporting documents', 'enclosures', 'attached', 'attachments', 'claims', 'office action', 'translation', 'certificate', '첨부서류', '첨부 서류', '증빙서류', '동봉', '첨부'),
    'reference_type': ('IDS', 'patent document', 'patent publication', 'non patent literature', 'NPL', 'foreign patent documents', 'US patents', 'US patent application publications', '논문', '비특허문헌', '특허문헌', '인용문헌', '문헌 유형'),
    'reference_number_and_kind_code': ('publication number', 'publication no', 'pub no', 'patent number', 'document number', 'kind code', 'DOI', 'URL', '공개번호', '등록번호', '문헌번호', '공보번호', '문헌종류', '국제공개번호'),
    'reference_date': ('publication date', 'date of publication', 'pub date', 'issue date', 'patent date', 'published', '공개일', '공고일', '등록일', '발행일', '발행일자'),
    'patentee_first_named_inventor_or_author': ('patentee', 'patentees', 'inventor', 'inventors', 'first named inventor', 'author', 'authors', 'proprietor', 'assignee', '특허권자', '권리자', '발명자', '대표발명자', '저자', '양수인'),
    'source_of_references': ('source of references', 'IDS list', 'cited references', 'references cited', 'international search report', 'search report', 'ISR', 'written opinion', 'WO ISA', 'office action', '인용문헌', '인용 문헌', '국제조사보고서', '조사보고서', '거절이유통지서'),
    'foreign_action_office_application_number_and_mailing_date': ('office action', 'notice of reasons for rejection', 'application number', 'mailing date', 'dispatch date', 'date mailed', 'KIPO', 'KIPMO', 'JPO', 'CNIPA', 'EPO', '발송일자', '발송일', '출원번호', '의견제출통지서', '거절이유통지서'),
    'date_first_cited_in_any_counterpart': ('first cited', 'first citation', 'first disclosure', 'date cited', 'first received', 'counterpart', '최초 인용', '최초인용일', '최초 통지', '인용일', '대응출원'),
    '3_month_safe_harbor_deadline': ('safe harbor', 'safe harbour', 'three month', '3 month', 'IDS deadline', 'first cited', 'IDS due', '3개월', '최초 통지일', '최초 인용일', 'IDS 기한'),
    'copies_attached': ('copies attached', 'copies enclosed', 'reference copies', 'enclosed references', 'attachments', 'cited documents', '문헌 사본', '인용문헌 첨부', '사본 첨부', '첨부', '동봉'),
    'english_translation_or_abstract': ('English abstract', 'English translation', 'translated abstract', 'English version', 'abstract', 'translation', 'Espacenet', '영문초록', '영문 초록', '영문 번역', '번역문', '영문'),
    'prosecution_stage': ('prosecution stage', 'first office action', 'non final', 'final rejection', 'allowance', 'issue fee', 'RCE', '심사 단계', '최초 거절', '최후 거절', '등록결정', '등록료'),
    'family_members_to_cross_cite': ('family members', 'patent family', 'counterpart', 'cross cite', 'cross citation', 'related applications', 'corresponding application', '패밀리', '패밀리 출원', '대응출원', '관련출원', '교차 인용'),
    'action_type': ('office action', 'non final', 'final rejection', 'restriction requirement', 'election of species', 'notice', 'OA', 'RR', '거절이유통지', '의견제출통지서', '한정요구', '선택요구', '최후거절'),
    'action_mailing_date': ('mailing date', 'date mailed', 'mailed on', 'dispatch date', 'notification date', 'office action', '발송일', '발송일자', '통지일', '발송 일자'),
    'response_due_date_shortened_period': ('shortened statutory period', 'SSP', 'response due', 'response deadline', 'reply due', 'three months', '답변기한', '응답기한', '의견서 제출기한', '지정기간', '3개월'),
    'final_6_month_date': ('six month', '6 month', 'statutory deadline', 'final deadline', 'maximum extension', 'absolute deadline', '6개월', '최종기한', '최종 기한', '법정기한'),
    'client_input_level': ('instructions', 'comments', 'response draft', 'proposed response', 'amendments', 'arguments', 'remarks', '지시사항', '검토의견', '대응안', '보정안', '의견서'),
    'instruction_course_of_action': ('response instructions', 'please respond', 'prepare response', 'file response', 'amend', 'argue', 'appeal', 'RCE', '대응 지시', '답변 지시', '보정', '의견서 제출', '심판청구'),
    'restriction_elected_group_or_species': ('restriction', 'election', 'elected group', 'group', 'species', 'claims elected', '한정요구', '선택', '선택군', '발명군', '종 선택'),
    'restriction_with_or_without_traverse': ('traverse', 'with traverse', 'without traverse', 'traversal', 'protest', '이의', '이의제기', '이의 없이', '이의신청'),
    'claim_amendments_provided': ('amended claims', 'claim amendments', 'claims amended', 'marked claims', 'replacement claims', 'claims attached', '보정 청구항', '청구항 보정', '보정안', '보정서', '청구항 수정'),
    'arguments_provided': ('arguments', 'remarks', 'response arguments', 'proposed arguments', 'inventor comments', '의견서', '반박', '의견', '주장', '검토의견'),
    'extension_of_time_authorized': ('extension of time', 'EOT', 'extend deadline', 'extension fee', 'authorize extension', '기간연장', '기간 연장', '연장료', '연장 승인'),
    'interview_requested': ('examiner interview', 'interview', 'telephone interview', 'interview request', 'examiner conference', '심사관 인터뷰', '인터뷰', '심사관 면담', '면담 요청'),
    'continuation_or_divisional_to_file': ('continuation', 'divisional', 'CIP', 'continuation in part', 'file a continuation', 'file a divisional', '계속출원', '계속 출원', '분할출원', '분할 출원'),
    'ids_to_file_with_response': ('IDS', 'information disclosure statement', 'with the response', 'together with response', 'submit references', 'IDS 제출', 'IDS 동시', '정보개시', '인용문헌 제출'),
    'notice_of_allowance_mailing_date': ('notice of allowance', 'NOA', 'notice of allowability', 'mailing date', 'mailed', 'PTOL', '등록결정서', '허여통지', '허여 통지', '발송일'),
    'issue_fee_due_date': ('issue fee due', 'issue fee deadline', 'payment due', 'fee due date', 'due date', 'PTOL', '등록료 납부기한', '등록료 기한', '납부기한', '등록료'),
    'instruction': ('pay issue fee', 'proceed to grant', 'proceed to issuance', 'issue fee instructions', 'do not pay', 'abandon', '등록료 납부', '등록 진행', '등록 포기', '납부 지시'),
    'continuation_to_be_filed_before_issue': ('continuation', 'divisional', 'before issuance', 'before issue', 'before grant', 'before payment', '계속출원', '분할출원', '등록 전', '발행 전'),
    'continuation_claims_or_scope': ('continuation claims', 'claim scope', 'scope of claims', 'unelected claims', 'broader claims', 'divisional claims', '계속출원 청구항', '분할 청구항', '청구범위', '권리범위'),
    'post_allowance_ids_qpids': ('QPIDS', 'post allowance IDS', 'IDS after allowance', 'after issue fee', 'RCE', 'IDS', '등록결정 후', '허여 후', '등록료 납부 후', '정보개시'),
    'amendment_after_allowance_rule_312': ('Rule 312', '312 amendment', 'amendment after allowance', 'post allowance amendment', 'after allowance', '허여 후 보정', '등록결정 후 보정', '보정서'),
    'assignee_to_print_on_patent': ('assignee to print', 'assignee name', 'printed on patent', 'issue in the name', 'patent face', '양수인', '권리자', '특허증 기재', '등록공보', '기재 명의'),
    'entity_status_confirmation': ('entity status', 'confirm entity', 'small entity', 'micro entity', 'large entity', 'undiscounted', '수수료 감면', '소기업', '중소기업', '지위 확인'),
    'applicant_inventor_corrections': ('applicant correction', 'inventor correction', 'correct inventorship', 'change name', 'correct address', '출원인 정정', '발명자 정정', '발명자 변경', '주소 정정', '성명 정정'),
    'client_requested_payment_date': ('pay by', 'payment requested', 'requested payment date', 'pay before', 'arrange payment', '납부 요청일', '납부 희망일', '납부 예정일', '납부 요청', '지급일'),
    'inquiry_type': ('invoice inquiry', 'billing inquiry', 'payment inquiry', 'outstanding', 'overdue', 'statement of account', 'credit note', '청구 문의', '송금 문의', '미납', '미수금', '정산', '청구서'),
    'invoice_numbers': ('invoice number', 'invoice no', 'invoice', 'invoices', 'debit note', 'debit number', '청구서 번호', '청구번호', '인보이스', '청구서'),
    'invoice_dates': ('invoice date', 'date of invoice', 'invoice issued', 'issued on', 'debit note date', '청구일', '청구일자', '청구서 발행일', '발행일'),
    'amount_and_currency': ('amount', 'total amount', 'total due', 'balance', 'currency', 'USD', 'KRW', 'JPY', 'CNY', 'EUR', '금액', '청구금액', '합계', '통화', '미화', '원화'),
    'payment_date': ('payment date', 'date paid', 'paid on', 'remittance date', 'transfer date', 'value date', '송금일', '송금일자', '지급일', '납부일', '입금일'),
    'payment_method_and_reference': ('wire transfer', 'bank transfer', 'remittance', 'transaction reference', 'payment reference', 'SWIFT', 'ACH', 'check', '송금', '계좌이체', '거래번호', '송금번호', '입금'),
    'matters_referenced': ('matter', 'matters', 'docket', 'reference', 'application number', 'patent number', 'client ref', '사건', '관리번호', '출원번호', '특허번호', '고객번호'),
    'po_number': ('purchase order', 'PO number', 'PO no', 'order number', 'purchase order reference', '발주번호', '발주서', '구매주문번호', '주문번호'),
    'billing_contact_bill_to_entity': ('bill to', 'billing contact', 'billing address', 'invoice to', 'billing entity', 'accounts payable', '청구처', '청구 담당자', '회계 담당', '청구 주소', '세금계산서'),
    'requested_reply_date': ('reply by', 'respond by', 'response requested', 'please advise by', 'reply deadline', '회신기한', '회신 기한', '답변기한', '회신 요청일'),
}


def queries_for(categories, registry):
    """Preserve the category/Excel-label prefix; replace only the description tail."""
    return {
        category+':'+d.key: category_handbook(category).splitlines()[0]+'\n'+d.label+'\n'+'; '.join(FIELD_KEYWORDS[d.key])
        for category in categories for d in registry.definitions(category) if d.key!='request_type'
    }


def validate():
    expected=set(FIELD_CONTEXT)-{'request_type'}
    if set(FIELD_KEYWORDS)!=expected:
        raise ValueError({'missing':sorted(expected-set(FIELD_KEYWORDS)), 'extra':sorted(set(FIELD_KEYWORDS)-expected)})
    if any(not values or any(not isinstance(v,str) or not v.strip() for v in values) for values in FIELD_KEYWORDS.values()):
        raise ValueError('Empty/invalid keyword vocabulary')


validate()

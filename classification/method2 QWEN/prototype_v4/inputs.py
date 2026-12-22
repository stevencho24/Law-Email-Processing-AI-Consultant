"""Lossless thread boundaries and metadata-only adapters; no category decisions."""
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
import hashlib
from pathlib import Path
import re

import extract_msg
from pydantic import BaseModel,ConfigDict
from typing import Literal


class StrictInput(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class Recipient(StrictInput):
    role:Literal['to','cc','bcc','unknown']
    name:str|None
    email:str|None


class Attachment(StrictInput):
    name:str|None
    file_type:str|None


class Boundary(StrictInput):
    uncertain:bool
    status:Literal['ambiguous','boundary_detected','no_boundary_detected']
    method:str
    reason:str|None


class ThreadInput(StrictInput):
    subject:str
    current_body:str
    quoted_history:str
    thread_separation:Boundary
    sender:str|None
    recipients:list[Recipient]|None
    attachments:list[Attachment]|None


class BodyInput(StrictInput):
    subject:str
    body:str

HEADERS={
    'from':r'(?:From|보낸\s*사람|발신자|发件人|寄件者|差出人|De)',
    'date':r'(?:Sent|Date|보낸\s*날짜|보낸\s*시간|보낸\s*일시|发送时间|寄件日期|送信日時|Envoyé)',
    'to':r'(?:To|받는\s*사람|수신자|收件人|宛先|À)',
    'subject':r'(?:Subject|제목|主题|主旨|件名|Objet)',
}
HEADER_PATTERNS={k:re.compile(r'^\s*>?\s*'+p+r'\s*[:：]',re.I) for k,p in HEADERS.items()}
ORIGINAL=re.compile(r'^\s*[-_]{2,}\s*(?:Original Message|Forwarded message|원본\s*메시지|전달된\s*메시지|转发邮件|原始邮件|転送メッセージ)\s*[-_]{2,}\s*$',re.I)
REPLY=re.compile(r'^\s*(?:On\s+.{1,350}\s+wrote:|.{1,200}님이\s*작성:|.{1,200}写道[:：])\s*$',re.I)


def separate_thread(body):
    lines=body.splitlines(keepends=True);offset=0;candidates=[];weak=[]
    for i,line in enumerate(lines):
        if ORIGINAL.match(line):candidates.append((offset,'original_message_separator'))
        if REPLY.match(line) and (re.search(r'\d|@',line) or '님이' in line or '写道' in line):
            candidates.append((offset,'reply_attribution'))
        if HEADER_PATTERNS['from'].match(line):
            kinds={kind for next_line in lines[i:i+12] for kind,pattern in HEADER_PATTERNS.items() if pattern.match(next_line)}
            if 'date' in kinds and len(kinds)>=3:candidates.append((offset,'multi_header_block'))
            else:weak.append(offset)
        if line.lstrip().startswith('>'):weak.append(offset)
        offset+=len(line)
    if candidates:
        cut,method=min(candidates)
        if cut==0 or not body[:cut].strip():
            return {'current_body':body,'quoted_history':'','thread_separation':{
                'uncertain':True,'status':'ambiguous','method':method,'reason':'Boundary at start; current message cannot be isolated safely.'}}
        uncertain=any(p<cut for p in weak)
        result={'current_body':body[:cut],'quoted_history':body[cut:],
                'thread_separation':{'uncertain':uncertain,'status':'boundary_detected','method':method,
                    'reason':'Earlier ambiguous quote/header marker.' if uncertain else None}}
    else:
        result={'current_body':body,'quoted_history':'','thread_separation':{
            'uncertain':bool(weak),'status':'ambiguous' if weak else 'no_boundary_detected',
            'method':'conservative_header_heuristic','reason':'Unconfirmed quote/header marker; full body retained.' if weak else None}}
    assert result['current_body']+result['quoted_history']==body
    return result


def attachment_record(name,mime=None):
    extension=Path(name).suffix.lower().lstrip('.') if name else ''
    return {'name':name or None,'file_type':extension or mime or None}


def read_msg_metadata(path):
    # Never initialize attachment objects: read only filename/MIME metadata streams.
    with extract_msg.Message(str(path),delayAttachments=True) as msg:
        sender=msg.sender
        recipients=[{'role':{1:'to',2:'cc',3:'bcc'}.get(int(r.type),'unknown'),
                     'name':r.name or None,'email':r.email or None} for r in msg.recipients]
        roots=sorted({p[0] for p in msg.listDir(streams=False,storages=True)
                      if len(p)==1 and p[0].startswith('__attach_version1.0_#')})
        attachments=[]
        for root in roots:
            name=msg.getStringStream([root,'__substg1.0_3707']) or msg.getStringStream([root,'__substg1.0_3704'])
            mime=msg.getStringStream([root,'__substg1.0_370E'])
            attachments.append(attachment_record(name,mime))
        return {'sender':sender or None,'recipients':recipients,'attachments':attachments}


def read_eml_metadata(path):
    # The MIME parser reads the container, but attachment payloads are never decoded,
    # opened, saved, passed to the model, or recursively inspected as nested emails.
    with Path(path).open('rb') as source:message=BytesParser(policy=policy.default).parse(source)
    recipients=[]
    for role in ('to','cc','bcc'):
        for name,address in getaddresses([str(v) for v in message.get_all(role,[])]):
            recipients.append({'role':role,'name':name or None,'email':address or None})
    attachments=[]
    def inventory(part):
        name=part.get_filename()
        if name or part.get_content_disposition()=='attachment' or part.get_content_maintype()=='message':
            attachments.append(attachment_record(name,part.get_content_type()));return
        if part.is_multipart():
            for child in part.iter_parts():inventory(child)
        elif part.get_content_maintype() not in ('text','multipart'):
            attachments.append(attachment_record(None,part.get_content_type()))
    inventory(message)
    return {'sender':str(message['From']) if message['From'] is not None else None,
            'recipients':recipients,'attachments':attachments}


def metadata(path,expected_sha256):
    path=Path(path)
    assert path.suffix.lower() in ('.msg','.eml')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:
        raise AssertionError('Original development source changed')
    try:
        adapter=read_msg_metadata if path.suffix.lower()=='.msg' else read_eml_metadata
        value=adapter(path)
        return value,{'status':'ok'}
    except Exception as error:
        return {'sender':None,'recipients':None,'attachments':None}, {'status':'unavailable','error_type':type(error).__name__}


def email_input(row,extra,thread_context):
    if not thread_context:return BodyInput(subject=row['subject'],body=row['body']).model_dump()
    return ThreadInput.model_validate({'subject':row['subject'],**separate_thread(row['body']),**extra}).model_dump()

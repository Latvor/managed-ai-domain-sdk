"""Wire shape controls with a separately constructed consumer fixture."""
import copy
import hashlib
import json
from importlib.resources import files

import pytest

from managed_ai_domain_sdk import DomainSdkError, decode_wire, encode_wire, semantic_action_digest
from managed_ai_domain_sdk.inquiry_codec import canonical_bytes, finding_transfer_digest
from managed_ai_domain_sdk import inquiry_wire

SCHEMA = json.loads(files('managed_ai_domain_sdk').joinpath('inquiry_schema.json').read_bytes())
DEFS = SCHEMA['$defs']


def fixture(name, *, pattern_index=0):
    def make(rule):
        if '$ref' in rule:
            return fixture(rule['$ref'].split('/')[-1])
        if 'const' in rule:
            return rule['const']
        if 'enum' in rule:
            return rule['enum'][0]
        if 'oneOf' in rule:
            return make(rule['oneOf'][pattern_index])
        if 'anyOf' in rule:
            return make(rule['anyOf'][0])
        kind = rule['type']
        if kind == 'object':
            result = {k: make(p) for k, p in rule['properties'].items()}
            for conditional in rule.get('allOf', []):
                when = conditional['if']['properties']
                if all(result[k] == v.get('const') or result[k] in v.get('enum', []) for k, v in when.items()):
                    for k, patch in conditional['then'].get('properties', {}).items():
                        result[k] = make({**rule['properties'][k], **patch})
            return result
        if kind == 'array':
            return [make(rule['items']) for _ in range(rule.get('minItems', 0))]
        if kind == 'integer':
            return rule.get('minimum', 0)
        if kind == 'null':
            return None
        if kind == 'boolean':
            return False
        if kind == 'string':
            if rule.get('format') == 'date-time':
                return '2026-12-03T00:00:00Z'
            if rule.get('pattern'):
                return 'a' * 64
            return '1'
        raise AssertionError(rule)
    return make(DEFS[name])


PORTS = (
    ('Registration','RegisterAck'), ('PrepareTurn','TurnAdmission'), ('AnchorAck','EffectReceipt'),
    ('ToolEffect','EffectReceipt'), ('DutyRead','WorkDuty'), ('ResumeWake','Ticket'),
    ('FrontierRead','FrontierPage'), ('EvidenceOffer','Ticket'), ('ReceiverQuery','ReceiverPage'),
    ('ReceiverReceipt','Ticket'), ('Registration','RegisterAck'), ('ResearchInquiryRequestV1','ResearchAck'),
    ('FindingPublish','Ticket'), ('FindingDelivery','ResearchReceiptV1'), ('ResumeWake','Ticket'),
    ('ReviewRequest','ReviewHandle'), ('ProbeRoster','CandidatePage'), ('ToolEffect','EffectReceipt'),
    ('ReturnSubmission','EffectReceipt'), ('GateInput','Ticket'), ('ResumeWake','Ticket'),
    ('EdgePageWrite','Ticket'), ('FrontierRead','FrontierPage'), ('SliceRequest','SliceReceipt'),
    ('RippleRequest','RipplePage'), ('ReviewRequest','ReviewHandle'), ('SliceRequest','SliceReceipt'),
    ('EvidenceOffer','Ticket'), ('ResumeWake','Ticket'), ('AttentionDirective','Ticket'),
    ('ExternalInquiry','Ticket'), ('EvidenceOffer','Ticket'),
)


def test_schema_resource_and_local_roundtrips():
    assert len(DEFS) == 101 and set(DEFS) == set(inquiry_wire.__all__)
    assert hashlib.sha256(json.dumps(SCHEMA, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == 'a42955778beb61aa6a97e3a1653da291658535f816b6ceade3296a74ff333ec3'
    for name in DEFS:
        value = fixture(name)
        assert json.loads(encode_wire(name, value)) == value
        assert decode_wire(name, json.dumps(value, ensure_ascii=True).encode()) == value
    for i in range(10):
        command = fixture('NativeCommand', pattern_index=i)
        assert decode_wire('NativeCommand', encode_wire('NativeCommand', command)) == command
    for source, target in PORTS:
        for name in (source, target, 'PortFailure'):
            value = fixture(name)
            assert json.loads(encode_wire(name, value)) == value
            assert decode_wire(name, json.dumps(value).encode()) == value
    # Domain-neutral codec aliases round-trip identically over the frozen Gen-1 wire schema.
    for neutral, canonical in (
        ('AskExternalInquiry', 'AskResearch'),
        ('InquiryAck', 'ResearchAck'),
        ('InquiryFindingV1', 'ResearchFindingV1'),
        ('InquiryOrigin', 'ResearchOrigin'),
        ('InquiryReceiptV1', 'ResearchReceiptV1'),
        ('InquiryRequestV1', 'ResearchInquiryRequestV1'),
    ):
        value = fixture(canonical)
        encoded = encode_wire(neutral, value)
        assert encoded == encode_wire(canonical, value)
        assert decode_wire(neutral, encoded) == value


def test_wire_negative_controls():
    cut = fixture('SourceCut')
    for invalid in ({**cut, 'snapshot_seq': True}, {**cut, 'snapshot_seq': 2**53},
                    {**cut, 'schema':'SourceCut/2'}, {**cut,'surplus':None}):
        with pytest.raises(DomainSdkError):
            encode_wire('SourceCut', invalid)
    for raw in (b'{"a":1,"a":2}', b'NaN', b'"\\ud800"'):
        with pytest.raises(DomainSdkError):
            decode_wire('SourceCut', raw)
    ref = fixture('GraphRefV2')
    del ref['source_edition']
    with pytest.raises(DomainSdkError):
        encode_wire('GraphRefV2', ref)


def test_semantic_identity_vectors():
    cut = {'edition':'e','graph':'g','instance':'i','namespace':'n','policy_revision':'p1',
           'schema':'SourceCut/1','snapshot_seq':1,'source_digest':'0'*64,
           'storage_epoch':'8521516943802915983','tenant':'t','workspace':'w'}
    basis = {'authority_revision':'a','catalog_digest':'0'*64,'cut_vector':[cut],
             'episode_id':'E','purpose_revision':'p','roster_revision':'r','schema':'PerspectiveBasis/1',
             'trajectory_edition':1,'trajectory_id':'τ'}
    command = {'tool':'defer_with_owner','arguments':{'work_id':'d','disposition':{
        'basis':basis,'cursor':None,'owner':'x','reason':'requires source',
        'wake_condition':'café','work_id':'d'}}}
    assert semantic_action_digest(command,basis) == 'fd069727f963c9f5c77a045c38d4b126ae49cf2c60cfeba29979b4524a80ca6c'
    for value, digest in ((['b','a','a'],'58977f1fcf185e1f98dabcc8d070fcc1d71f785107cceeac8a01e645097d0ce8'),
                          (['a','a','b'],'2819ab78cc3edbe00e0df2eed49a4a1cc7a1003c42f96fa6e24d8c7a5a63d9b6'),
                          ({'\ue000':'bmp','\U00010000':'plane'},'00c147be903e8a68a657374db80269e9fea298d0f77653b193c2d2dc6fde52ae')):
        assert hashlib.sha256(canonical_bytes(value)).hexdigest() == digest
    altered = copy.deepcopy(basis)
    altered['purpose_revision']='changed'
    assert semantic_action_digest(command,basis) != semantic_action_digest(command,altered)
    finding=fixture('ResearchFindingV1')
    finding['transfer_digest']=finding_transfer_digest(finding)
    assert finding_transfer_digest(finding)==finding['transfer_digest']
    assert finding['transfer_digest'] != hashlib.sha256(encode_wire('ResearchFindingV1',finding)).hexdigest()

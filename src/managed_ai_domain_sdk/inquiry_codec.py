"""Pure closed-wire validation and semantic identities for inquiry edition one."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from importlib.resources import files
from typing import Any

from .inquiry_wire import NativeCommand, PerspectiveBasis, ResearchFindingV1
from .types import DomainSdkError, canonical_json_bytes, require, sha256_bytes, strict_json_loads

INQUIRY_SCHEMA_SHA256 = "a42955778beb61aa6a97e3a1653da291658535f816b6ceade3296a74ff333ec3"


def _load_pinned_schema(raw: bytes) -> dict[str, Any]:
    doc = strict_json_loads(raw, label="inquiry_schema.json")
    actual = sha256_bytes(canonical_json_bytes(doc))
    require(
        actual == INQUIRY_SCHEMA_SHA256,
        f"inquiry_schema.json digest mismatch: expected {INQUIRY_SCHEMA_SHA256}, got {actual}",
    )
    return dict(doc)


_SCHEMA = _load_pinned_schema(files(__package__).joinpath('inquiry_schema.json').read_bytes())
_DEFS = _SCHEMA['$defs']
NEUTRAL_WIRE_ALIASES: dict[str, str] = {
    'AskExternalInquiry': 'AskResearch',
    'InquiryAck': 'ResearchAck',
    'InquiryFindingV1': 'ResearchFindingV1',
    'InquiryOrigin': 'ResearchOrigin',
    'InquiryReceiptV1': 'ResearchReceiptV1',
    'InquiryRequestV1': 'ResearchInquiryRequestV1',
}
_SAFE_INT = 2**53 - 1
_SET_FIELDS = frozenset({
    'PerspectiveBasis.cut_vector', 'LocalSearch.cut_vector',
    'DecisionValue.beneficiaries', 'OverlapJudgment.shared_basis',
    'OverlapJudgment.recipients', 'SettlementProposal.required_returns',
    'SettlementProposal.actual_returns', 'SettlementProposal.receiving_receipts',
    'SettlementProposal.open_work', 'SettlementProposal.alternatives_addressed',
    'Branch.candidate_ids', 'Joint.work_ids', 'AttentionAnchor.open_obligation_refs',
    'WorkDuty.dependencies', 'AttentionEvent.protected_roles', 'EdgeWitness.basis',
    'FrontierRead.roots', 'FrontierRead.relations', 'FrontierRead.directions',
    'Authorization.read_grants', 'Authorization.slice_grants',
    'ExternalInquiry.aliases', 'ReviewRequest.seeds',
})


def _json_value(value: object) -> None:
    if isinstance(value, str):
        try:
            value.encode('utf-8')
        except UnicodeError as exc:
            raise DomainSdkError('invalid Unicode scalar') from exc
    elif type(value) is int:
        require(abs(value) <= _SAFE_INT, 'unsafe JSON integer')
    elif isinstance(value, float):
        require(math.isfinite(value), 'nonfinite JSON number')
    elif isinstance(value, dict):
        for k, v in value.items():
            require(isinstance(k, str), 'JSON key must be string')
            _json_value(k)
            _json_value(v)
    elif isinstance(value, list):
        for v in value:
            _json_value(v)
    else:
        require(value is None or type(value) is bool, 'not a JSON value')


def _matches(value: Any, rule: dict) -> bool:
    try:
        _validate(value, rule)
    except DomainSdkError:
        return False
    return True


def _utc(value: str) -> bool:
    if not re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d[:]\d\d[:]\d\d(?:\.\d+)?Z', value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _validate(value: Any, rule: dict) -> None:
    if '$ref' in rule:
        _validate(value, _DEFS[rule['$ref'].removeprefix('#/$defs/')])
    if 'const' in rule:
        require(type(value) is type(rule['const']) and value == rule['const'], 'wrong constant')
    if 'enum' in rule:
        require(any(type(value) is type(v) and value == v for v in rule['enum']), 'wrong enum')
    types = {'object': dict, 'array': list, 'string': str, 'integer': int,
             'boolean': bool, 'null': type(None)}
    if 'type' in rule:
        t = rule['type']
        require((type(value) in (int, float)) if t == 'number' else type(value) is types[t],
                f'expected {t}')
    for op in ('oneOf', 'anyOf'):
        if op in rule:
            n = sum(_matches(value, child) for child in rule[op])
            require(n == 1 if op == 'oneOf' else n > 0, f'invalid {op}')
    if isinstance(value, dict):
        props = rule.get('properties', {})
        require(set(rule.get('required', ())) <= value.keys(), 'missing required member')
        if rule.get('additionalProperties') is False:
            require(value.keys() <= props.keys(), 'foreign member')
        for k in value.keys() & props.keys():
            try:
                _validate(value[k], props[k])
            except DomainSdkError as exc:
                raise DomainSdkError(f'{k}: {exc}') from exc
    if isinstance(value, list):
        require(len(value) >= rule.get('minItems', 0), 'too few items')
        if 'maxItems' in rule:
            require(len(value) <= rule['maxItems'], 'too many items')
        if 'items' in rule:
            for v in value:
                _validate(v, rule['items'])
    if isinstance(value, str):
        require(len(value) >= rule.get('minLength', 0), 'empty string')
        if 'pattern' in rule:
            require(re.search(rule['pattern'], value) is not None, 'pattern mismatch')
        if rule.get('format') == 'date-time':
            require(_utc(value), 'expected UTC timestamp')
    if 'minimum' in rule:
        require(value >= rule['minimum'], 'below minimum')
    for child in rule.get('allOf', ()):
        _validate(value, child)
    if 'if' in rule and _matches(value, rule['if']):
        _validate(value, rule['then'])


def _canonical_definition_name(name: str) -> str:
    return NEUTRAL_WIRE_ALIASES.get(name, name)


def _definition(name: str) -> dict:
    canonical = _canonical_definition_name(name)
    require(canonical in _DEFS, f'unknown wire definition: {name}')
    return _DEFS[canonical]


def decode_wire(definition: str, payload: bytes) -> object:
    canonical = _canonical_definition_name(definition)
    value = strict_json_loads(payload, require_object=False)
    _json_value(value)
    _validate(value, _definition(canonical))
    _normal(value, {'$ref': f'#/$defs/{canonical}'})
    return value


def encode_wire(definition: str, value: object) -> bytes:
    canonical = _canonical_definition_name(definition)
    _json_value(value)
    _validate(value, _definition(canonical))
    _normal(value, {'$ref': f'#/$defs/{canonical}'})
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def _jcs_float(value: float) -> str:
    if value == 0:
        return '0'
    text = repr(value).lower()
    if 'e' not in text:
        return text.removesuffix('.0')
    mantissa, exponent = text.split('e')
    exp = int(exponent)
    if -6 <= exp < 21:
        from decimal import Decimal
        return format(Decimal(text), 'f')
    return mantissa.removesuffix('.0') + 'e' + ('+' if exp >= 0 else '-') + str(abs(exp))


def canonical_bytes(value: Any) -> bytes:
    """JCS representation; strings sorted by UTF-16 code units."""
    _json_value(value)
    if type(value) is float:
        return _jcs_float(value).encode()
    if isinstance(value, dict):
        return b'{' + b','.join(canonical_bytes(k) + b':' + canonical_bytes(value[k])
                                for k in sorted(value, key=lambda k: k.encode('utf-16-be'))) + b'}'
    if isinstance(value, list):
        return b'[' + b','.join(map(canonical_bytes, value)) + b']'
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def _cut_scope(cut: dict) -> tuple:
    return tuple(cut[k] for k in ('tenant', 'workspace', 'instance', 'graph', 'namespace'))


def _check_identity(name: str, value: dict) -> None:
    if name in ('PerspectiveBasis', 'LocalSearch'):
        seen = set()
        for cut in value['cut_vector']:
            key = _cut_scope(cut)
            require(key not in seen, 'duplicate scoped cut')
            seen.add(key)
    if name == 'GraphRefV2':
        require(_cut_scope(value['locator']) == _cut_scope(value['cut']), 'foreign cut scope')
    if name == 'SourceCut':
        require(re.fullmatch(r'[0-9]+', value['storage_epoch']) is not None, 'invalid storage epoch')
    if name in ('GitSpan', 'SliceRequest'):
        require(value['start_byte'] <= value['end_byte_exclusive'], 'inverted byte span')


def _normal(value: Any, rule: dict, name: str = '') -> Any:
    if '$ref' in rule:
        name = rule['$ref'].split('/')[-1]
        return _normal(value, _DEFS[name], name)
    for op in ('oneOf', 'anyOf'):
        if op in rule:
            for option in rule[op]:
                if _matches(value, option):
                    return _normal(value, option)
    if isinstance(value, list) and 'items' in rule:
        return [_normal(v, rule['items']) for v in value]
    if isinstance(value, dict):
        _check_identity(name, value)
        out = {}
        for k, v in value.items():
            item = _normal(v, rule.get('properties', {}).get(k, {}))
            if f'{name}.{k}' in _SET_FIELDS:
                members = {canonical_bytes(x): x for x in item}
                item = [members[x] for x in sorted(members)]
            out[k] = item
        return out
    return value


def semantic_action_digest(command: NativeCommand, original_basis: PerspectiveBasis) -> str:
    encode_wire('NativeCommand', command)
    encode_wire('PerspectiveBasis', original_basis)
    value = {'basis': _normal(original_basis, {'$ref': '#/$defs/PerspectiveBasis'}),
             'command': _normal(command, {'$ref': '#/$defs/NativeCommand'})}
    return sha256_bytes(canonical_bytes(value))


def finding_transfer_digest(finding: ResearchFindingV1) -> str:
    encode_wire('ResearchFindingV1', finding)
    value = _normal(finding, {'$ref': '#/$defs/ResearchFindingV1'})
    del value['transfer_digest']
    return sha256_bytes(canonical_bytes(value))

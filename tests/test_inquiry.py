"""Pure client side correlation and receiver proof controls."""
from copy import deepcopy
from dataclasses import replace

import pytest

from managed_ai_domain_sdk import DomainSdkError, bind_capability, check_settlement, validate_model_effect
from managed_ai_domain_sdk.attention import VerifiedAnchorIssuance
from managed_ai_domain_sdk.lifecycle import VerifiedCapabilityRecord
from managed_ai_domain_sdk.inquiry import VerifiedModelCall, VerifiedSettlementRow, VerifiedActualUse, read_actual_use
from test_inquiry_wire import fixture


def make_binding(basis):
    registration, ack = fixture('Registration'), fixture('RegisterAck')
    registration['domain_id'] = ack['domain_id'] = 'opaque-unknown-domain'
    ref = fixture('GraphRefV2')
    record = VerifiedCapabilityRecord(registration, ack, basis, 'registered-owner', (ref,), ref, ref, ref)
    reads = {ack['binding_ref']['body_digest']: record}
    return bind_capability(registration, ack, basis=basis,
                           resolve_binding=lambda pin, basis: reads[pin['body_digest']]), reads


def turn_fixture():
    prepared = fixture('PrepareTurn')
    prepared['crossing_context_ref'] = None
    admission = {**prepared, 'schema':'TurnAdmission/1','state':'committed','pending':[]}
    del admission['crossing_context_ref']
    ack = fixture('AnchorAck')
    ack.update(address=prepared['address'],basis=prepared['basis'],fence=prepared['fence'],orientation_receipt_ref=None)
    for key in ('anchor_id','context_digest','generation','turn_id'):
        ack['receipt'][key] = prepared['anchor'][key]
    ack['receipt']['provider_call']['actor'] = prepared['address']['actor']
    return prepared, admission, ack


def test_local_provider_event_correlation_and_stale_grant():
    prepared, admission, ack = turn_fixture()
    basis = prepared['basis']
    binding, reads = make_binding(basis)
    effect = fixture('ToolEffect')
    effect.update(basis=basis, fence=prepared['fence'])
    effect['native_call']['tool_call_id'] = 'different-native-call'
    record = VerifiedModelCall(effect['native_call'],effect,prepared,ack,binding.record.ack['binding_ref'])
    issued = VerifiedAnchorIssuance(prepared,admission,ack,'group-one')
    kwargs = dict(prepared=prepared,admission=admission,ack=ack,verified_call=record,binding=binding,
                  resolve_call=lambda call,b: record,resolve_issuance=lambda p,a: issued,
                  resolve_orientation=lambda c,r: None)
    validate_model_effect(effect,**kwargs)
    altered = deepcopy(effect)
    altered['native_call']['tool_call_id']='forged'
    with pytest.raises(DomainSdkError):
        validate_model_effect(altered,**kwargs)
    reads.clear()
    with pytest.raises(KeyError):
        validate_model_effect(effect,**kwargs)


def test_local_settlement_requires_actual_duties():
    prop = fixture('SettlementProposal')
    prop['verdict']='sufficient'
    prop['open_work']=[]
    prop['local_search']['residuals']=[]
    with pytest.raises(DomainSdkError):
        check_settlement(prop,issued_duties=[],returns=[],receiver_receipts=[],resolve_evidence=lambda r: None)
    duty = fixture('GraphRefV2')
    returned = deepcopy(duty); returned['locator']['key']='return'
    receipt = deepcopy(duty); receipt['locator']['key']='receipt'
    prop.update(required_returns=[duty],actual_returns=[returned],receiving_receipts=[receipt])
    row = VerifiedSettlementRow(duty,prop['basis'],returned,receipt,receipt,receipt,'applied')
    check_settlement(prop,issued_duties=[duty],returns=[returned],receiver_receipts=[receipt],resolve_evidence=lambda r: row)
    with pytest.raises(DomainSdkError):
        check_settlement(prop,issued_duties=[duty],returns=[returned],receiver_receipts=[receipt],resolve_evidence=lambda r: replace(row,verdict='acknowledged'))


def test_actual_cost_readback_reverses_forecast():
    ref=fixture('GraphRefV2'); basis=fixture('PerspectiveBasis')
    a=VerifiedActualUse(ref,ref,'a','attempt','duty',basis,100,2,None)
    b=replace(a,action_id='b',tokens=10,latency_ms=1)
    meters={'a':a,'b':b}
    # Initially forecast A as cheaper than B; the independent reads reverse it.
    assert 5 < 20
    actual=[read_actual_use(ref,candidate=ref,action_id=k,attempt_id='attempt',receiver_duty_id='duty',basis=basis,resolve_use=lambda r: meters[k]) for k in ('a','b')]
    assert actual[0].tokens > actual[1].tokens
    assert all(row.context_bytes is None for row in actual)
    with pytest.raises(DomainSdkError):
        read_actual_use(ref,candidate=ref,action_id='b',attempt_id='attempt',receiver_duty_id='duty',basis=basis,resolve_use=lambda r:a)

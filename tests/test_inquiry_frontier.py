"""Committed frontier transition controls, independent of physical page width."""
from copy import deepcopy
from dataclasses import replace

import pytest

from managed_ai_domain_sdk import DomainSdkError, check_frontier_step
from managed_ai_domain_sdk.inquiry import FrontierProgress, VerifiedFrontierTransition
from test_inquiry_wire import fixture


def test_frontier_progress_is_native_not_token_churn():
    req=fixture('FrontierRead'); req['cursor']=None
    page=fixture('FrontierPage')
    page.update(query_id=req['query_id'],generation=req['generation'],basis=req['basis'],input_cursor=None,next_cursor='one',state='more')
    proof=VerifiedFrontierTransition(req,page,None,0,1,(),('late',))
    progress=FrontierProgress(0,frozenset(),frozenset())
    check_frontier_step(req,page,committed_progress=progress,resolve_transition=lambda r:proof)
    with pytest.raises(DomainSdkError):
        check_frontier_step(req,page,committed_progress=progress,resolve_transition=lambda r:replace(proof,after_position=0))
    with pytest.raises(DomainSdkError):
        check_frontier_step(req,page,committed_progress=replace(progress,seen_cursors=frozenset({'one'})),resolve_transition=lambda r:proof)
    page2=deepcopy(page);page2.update(state='exhausted',next_cursor=None)
    with pytest.raises(DomainSdkError):
        check_frontier_step(req,page2,committed_progress=progress,resolve_transition=lambda r:replace(proof,page=page2))

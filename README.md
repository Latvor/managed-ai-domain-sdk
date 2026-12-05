# managed-ai-domain-sdk

Thin, pure standard-library shared SDK for Managed AI vertical domain repositories. Composes published runtime, graph, and profiling contracts without duplicating their implementations. The SDK names no vertical domain: verticals plug in through `bindings/binding.json` and the provider registry.

## Plug-in surface

Two subpackages form the cross-repository surface. Prefer them over the flat module names.

| Package | Contents |
| --- | --- |
| `contracts/` | Pure, I/O-free shapes. `plan.py`: `managed-ai-plan-ir/1` (`PlanIR`, `PlanStepIR`, `PlanLimits`, `ObservationPin`, `CompiledEnvelope`, `PlanProposal`) and the shared refusal codes raised as `PlanRefused(step, code)`. `binding.py`: `domain-binding/1` validation. `envelopes.py`: `ObservationEnvelope`, `EvidenceVerdict`, `PublicationIntent`. `loop_control.py`: `ControlInput`, the `Proceed`/`Held`/`Retryable`/`Terminal` transition proposals and `narrow_admission`. `registration.py`: `ProviderDescriptor`. |
| `ports/` | `provider.py`: `DomainProvider` (`observe`, `propose`, `verify`, `project`). `plan_compiler.py`: `PlanCompilerPort` and `select_compiler`. `registry.py`: `ProviderRegistry`, the one registry keyed `(provider_id, capability, protocol, edition)`. `conformance.py`: `validate_binding` and `run_compiler_vectors`. |
| `adapters/` | Effectful helpers outside the pure surface. `profiling_sensor.py` is the only module that starts a process. |

Rules:

- The SDK contains no plan compiler. Backends implement `PlanCompilerPort` in their own repositories and declare the operation families they own (for example `graph.` or `tool:`). `select_compiler` returns the one backend that owns every family in a plan. It refuses with `identity-or-op` when no backend owns a family, `mixed-backend` when a plan spans backends, and `adapter-edition` when the binding pins an edition that is not registered.
- A vertical publishes `bindings/binding.json` (`domain-binding/1`) with the four ports `intake`, `propose`, `evidence` and `publish`. Each port names an entry `bindings/<file>.py:<symbol>`, its envelope contract and its effects, or declares `{"status": "unsupported"}`. A missing port is an error. `propose` also names `compiler: <backend-id>/<major>@<edition>`. `domain.json` can pin the binding with `"binding": {"path": "bindings/binding.json", "sha256": "..."}`.
- `AmbiguityExtractorRegistry`, `OwnershipExtractorRegistry` and `get_default_extractor_registry` are deprecated views over `ProviderRegistry` and keep working. All other existing imports are unchanged.

## Architecture

Every domain-facing capability lives in one focused, acyclic module over the pure-leaf `types.py` contract layer:

| Module | Contract / Schema | Responsibility |
| --- | --- | --- |
| `types.py` | Core schemas & strict JSON | Immutable dataclasses, strict duplicate-key & finite-JSON parsing, canonical SHA-256 sealing. |
| `manifest.py` | `managed-ai-domain/1`, `cluster-orientation-cue/1`, `orientation-receipt/1` | Verifies `domain.json` + `catalogue.json` byte/SHA-256 pins, `entry_sources` and 2nd-hop practice pointers, orientation cues/receipts, and domain upgrade readiness. |
| `lifecycle.py` | `domain-sdk-lifecycle/1` | Enforces the 4-stage continuous graph-coupled lifecycle (`ingest -> probe-and-enrich -> predict-and-recompose -> validate-and-settle`), focused single-dimension lenses (`<= 10` axes), Compass branch-and-rejoin routing on overlap, and single-owner `A ⊕ B` seam contracts. |
| `coverage.py` | `domain-sdk-coverage/1` | Universal Tier 0 / 1 / 2 incremental $O(\Delta)$ coverage state machine: content-addressed keys, `> 12 KB` No-Middle-Truncation contiguous chunking, `<= 5`/batch Code cap, runtime-launchable calibrated scout tier (`tier2_calibrated_scout` with explicit `model_id`, `effort`, and `calibration_receipt_sha`, rejecting uncalibrated or solo `flash_lite`), and the 5 universal "Ingestion Done" meters. |
| `attention.py` | `domain-sdk-attention/1` | Strictly separate orthogonal `(R_known, U_graph)` attention queues, domain-agnostic Jaccard peer-group sibling-symmetry incidence matrix, generic `T -> T` field/claim conservation auditor, and end-to-end compounding cost-flow (`f_daily * cost_step`). |
| `sensor_binding.py` | `domain-sdk-sensor-binding/1` | Shared recursive sensor-discovery binding composing sibling `profiling.py sensor-discovery` (`plan-delta`, `nyquist-gate`, `harvest-collisions`, `register-sensor`) with Corollary 8.1 Nyquist $q \le 4$ calibration and `C_fidelity` open residuals. Process launch is delegated to `adapters/profiling_sensor.py`. |
| `ambiguity.py` | `open-unknown/1` | Cross-domain open-unknown / ambiguity-frontier tracker, pre-promotion epistemic gate (`PASS_E1`, `PASS_BOUNDED_E2_E3`, `BLOCK_UNRESOLVED_IN_REPO`, `REFRAME_OR_REFUTE`), `premature_stop_hop` diagnostics, and deterministic pure-stdlib static code ambiguity scanner (Go, Rust, Python, TypeScript/JavaScript, SQL, Shell). |
| `cli.py` | `python -m managed_ai_domain_sdk` | Command-line entrypoint (`validate-domain`, `validate-binding`, `audit-symmetry`, `audit-conservation`, `compounding-cost`, `coverage-meters`, `ambiguity-scan`, `promotion-gate`, `ecosystem-ownership-check`, `self-check`) exiting `0` on pass, `1` on failed gate/validation, or `2` on invalid input. The self-check runs on neutral synthetic fixtures. |

## Usage

```bash
python -B -m managed_ai_domain_sdk self-check
python -B -m managed_ai_domain_sdk validate-domain PATH_TO_DOMAIN_REPO
python -B -m managed_ai_domain_sdk validate-binding PATH_TO_DOMAIN_REPO
python -B -m managed_ai_domain_sdk audit-symmetry SYMMETRY_INPUT.json
python -B -m managed_ai-domain-sdk audit-conservation CONSERVATION_INPUT.json
python -B -m managed_ai_domain_sdk compounding-cost COST_FLOW_INPUT.json
python -B -m managed_ai_domain_sdk coverage-meters COVERAGE_INPUT.json
python -B -m managed_ai_domain_sdk ambiguity-scan PATH_TO_SOURCE_FILE
python -B -m managed_ai_domain_sdk promotion-gate FRONTIER_INPUT.json
```

## Probe coverage

Pass `probe_evidence` to `compute_coverage_meters`, `plan_incremental_coverage`, or
`coverage-meters` when completion depends on a probe. Use an empty object when
required evidence is missing. Omitting the field computes ingestion coverage
from the existing anchor, chunk, and attestation meters.

Bind the probe to an independently defined roster with `scope_ref`. Supply
`sensor_id`, `sensor_layer`, and `predicate_owner` to identify the instrument and
the authority for its rule. Report `eligible`, `inspected`, and optionally
`not_applicable` from that scope. A `succeeded` probe also supplies a pinned
`evidence_ref` and a `violation_count`. Use `failed` or `not_run` when the probe
could not complete, and leave `violation_count` unset.

The gate requires at least one eligible subject, successful inspection of every
eligible subject, and zero violations. The report preserves the probe's
attribution, denominator, and unknown coverage alongside the SDK's ingestion
meters. A fully inspected run can report 100% probe coverage and still block
completion if the probe found violations. When probe evidence is supplied, the
CLI exits 1 for incomplete ingestion.

## Verification

```bash
python -B -m pytest -q
```

"""LangGraph StateGraph orchestrator connecting GrowthOrbit AI deterministic and AI layers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from cache.cache_service import GrowthOrbitCacheService
from graph.state import GrowthOrbitGraphState, create_initial_state
from llm.campaign_reasoner import CampaignReasoner
from llm.creative_intelligence import CreativeIntelligenceAnalyzer
from llm.gemini_client import GeminiClient
from rag.retriever import CampaignKnowledgeRetriever
from tools.brief_retriever import BriefNotFoundError, BriefRetriever
from tools.confidence_engine import ConfidenceAssessmentReport, EvidenceConfidenceEngine
from tools.database_manager import DatabaseError, DatabaseManager
from tools.evidence_retriever import EvidenceRetriever, RetrievedCaseEvidence
from tools.optimizer import BudgetOptimizationEngine, OptimizationResult
from tools.request_parser import MarketingRequestRecord, RequestParser
from tools.validator import (
    AllocationItem,
    CaseOutputPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    OutputPrimaryMetric,
    OutputSecondaryMetric,
    RiskAndConstraintValidator,
    ScopeRef,
    ValidationResult,
)


class GrowthOrbitOrchestrator:
    """Builds and executes the 9-node GrowthOrbit AI LangGraph workflow."""

    def __init__(
        self,
        *,
        dataset_dir: str | Path = "dataset",
        repo_root: str | Path = ".",
        db_manager: DatabaseManager | None = None,
        brief_retriever: BriefRetriever | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        rag_retriever: CampaignKnowledgeRetriever | None = None,
        auto_init_rag: bool = True,
        cache_service: GrowthOrbitCacheService | None = None,
        gemini_client: GeminiClient | None = None,
        creative_analyzer: CreativeIntelligenceAnalyzer | None = None,
        reasoner: CampaignReasoner | None = None,
        confidence_engine: Any = EvidenceConfidenceEngine,
        optimizer: Any = BudgetOptimizationEngine,
        validator: Any = RiskAndConstraintValidator,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.repo_root = Path(repo_root)
        self.db_manager = db_manager or DatabaseManager(self.dataset_dir)
        self.brief_retriever = brief_retriever or BriefRetriever(self.dataset_dir / "campaign_briefs")
        self.evidence_retriever = evidence_retriever or EvidenceRetriever(
            self.db_manager, dataset_dir=self.dataset_dir
        )
        self._rag_retriever = rag_retriever
        self.auto_init_rag = auto_init_rag
        self.cache = cache_service or GrowthOrbitCacheService()
        self.gemini = gemini_client or GeminiClient()
        self.creative_analyzer = creative_analyzer or CreativeIntelligenceAnalyzer(
            gemini_client=self.gemini,
            cache_service=self.cache,
            dataset_dir=self.dataset_dir,
        )
        self.reasoner = reasoner or CampaignReasoner(gemini_client=self.gemini)
        self.confidence_engine = confidence_engine
        self.optimizer = optimizer
        self.validator = validator
        self._compiled_graph = None

    def _get_rag_retriever(self) -> CampaignKnowledgeRetriever | None:
        if self._rag_retriever is not None:
            return self._rag_retriever
        if not self.auto_init_rag:
            return None
        retriever = CampaignKnowledgeRetriever.from_paths(
            dataset_dir=self.dataset_dir,
            repo_root=self.repo_root,
        )
        if retriever.vector_store.count() == 0:
            retriever.build_index(include_measurement_definitions=True)
        self._rag_retriever = retriever
        return self._rag_retriever

    @staticmethod
    def _record_meta(
        state: GrowthOrbitGraphState,
        *,
        node_name: str,
        node_status: str,
        workflow_status: str | None = None,
        updates: dict[str, Any] | None = None,
        warning: str | None = None,
    ) -> dict[str, Any]:
        meta = dict(state.get("execution_metadata") or {})
        history = list(meta.get("node_history") or [])
        history.append(node_name)
        meta["node_history"] = history
        statuses = dict(meta.get("node_statuses") or {})
        statuses[node_name] = node_status
        meta["node_statuses"] = statuses
        if workflow_status is not None:
            meta["status"] = workflow_status
        if warning:
            warnings = list(meta.get("warnings") or [])
            warnings.append(warning)
            meta["warnings"] = warnings
        if updates:
            meta.update(updates)
        return meta

    # ------------------------------------------------------------------
    # Node 1: Request Parser
    # ------------------------------------------------------------------
    def request_parser_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        raw = state.get("request")
        errors = list(state.get("errors") or [])

        try:
            if isinstance(raw, MarketingRequestRecord):
                parsed = raw
            elif isinstance(raw, dict):
                required = (
                    "case_id",
                    "campaign_id",
                    "question",
                    "as_of",
                    "decision_deadline",
                    "budget_usd",
                    "objective",
                    "success_event",
                    "secondary_metric",
                    "secondary_operator",
                    "secondary_limit_pct",
                )
                missing = [k for k in required if raw.get(k) is None or str(raw.get(k)).strip() == ""]
                if missing:
                    raise ValueError(f"Missing required request fields: {missing}")

                as_of = str(raw["as_of"]).strip()
                question = str(raw["question"])
                ov_raw = raw.get("outcome_value_usd")
                ic_raw = raw.get("incentive_cost_usd")
                directives = raw.get("directives") or RequestParser.extract_directives(question, as_of)

                parsed = MarketingRequestRecord(
                    case_id=str(raw["case_id"]).strip(),
                    campaign_id=str(raw["campaign_id"]).strip(),
                    question=question,
                    as_of=as_of,
                    decision_deadline=str(raw["decision_deadline"]).strip(),
                    budget_usd=float(raw["budget_usd"]),
                    objective=str(raw["objective"]).strip(),  # type: ignore[arg-type]
                    success_event=str(raw["success_event"]).strip(),
                    outcome_value_usd=(
                        float(ov_raw) if ov_raw is not None and str(ov_raw).strip() != "" else None
                    ),
                    incentive_cost_usd=(
                        float(ic_raw) if ic_raw is not None and str(ic_raw).strip() != "" else None
                    ),
                    secondary_metric=str(raw["secondary_metric"]).strip(),
                    secondary_operator=str(raw["secondary_operator"]).strip(),  # type: ignore[arg-type]
                    secondary_limit_pct=float(raw["secondary_limit_pct"]),
                    directives=directives,
                )
            else:
                raise ValueError(f"Unsupported request payload type: {type(raw).__name__}")

            if not parsed.case_id.strip() or not parsed.campaign_id.strip() or not parsed.question.strip():
                raise ValueError("case_id, campaign_id, and question must be non-empty.")

            return {
                "parsed_request": parsed,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="request_parser_node",
                    node_status="ok",
                    workflow_status="request_parsed",
                ),
            }
        except (ValidationError, ValueError, TypeError) as exc:
            err_msg = f"INVALID_REQUEST: {exc}"
            errors.append(err_msg)
            return {
                "parsed_request": None,
                "errors": errors,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="request_parser_node",
                    node_status="failed",
                    workflow_status="invalid_request",
                ),
            }

    # ------------------------------------------------------------------
    # Node 2: Structured SQLite & Brief Evidence Retrieval
    # ------------------------------------------------------------------
    def structured_evidence_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        errors = list(state.get("errors") or [])
        if req is None:
            errors.append("MISSING_PARSED_REQUEST: Cannot retrieve structured evidence without parsed_request.")
            return {
                "structured_evidence": None,
                "errors": errors,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="structured_evidence_node",
                    node_status="failed",
                    workflow_status="missing_evidence",
                ),
            }

        try:
            redis_ok = self.cache.redis.health_check()
            brief = self.cache.get_or_load_brief(self.brief_retriever, req.campaign_id)
            evidence = self.evidence_retriever.retrieve_case_evidence(
                case_id=req.case_id,
                campaign_id=req.campaign_id,
                as_of=req.as_of,
                success_event=req.success_event,
                secondary_metric=req.secondary_metric,
                reference_delivery_ids=req.directives.reference_delivery_ids,
            )
            excluded = sorted(evidence.registry.excluded_ids())
            if not evidence.scopes:
                errors.append(
                    f"MISSING_EVIDENCE: No case_scopes found for case_id='{req.case_id}'."
                )
                return {
                    "campaign_brief": brief,
                    "structured_evidence": evidence,
                    "errors": errors,
                    "execution_metadata": self._record_meta(
                        state,
                        node_name="structured_evidence_node",
                        node_status="missing_scopes",
                        workflow_status="missing_evidence",
                        updates={
                            "excluded_post_cutoff_ids": excluded,
                            "redis_available": redis_ok,
                        },
                    ),
                }

            return {
                "campaign_brief": brief,
                "structured_evidence": evidence,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="structured_evidence_node",
                    node_status="ok",
                    workflow_status="evidence_retrieved",
                    updates={
                        "excluded_post_cutoff_ids": excluded,
                        "redis_available": redis_ok,
                    },
                ),
            }
        except (BriefNotFoundError, DatabaseError, OSError) as exc:
            errors.append(f"MISSING_EVIDENCE: {exc}")
            return {
                "structured_evidence": None,
                "errors": errors,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="structured_evidence_node",
                    node_status="failed",
                    workflow_status="missing_evidence",
                ),
            }

    # ------------------------------------------------------------------
    # Node 3: RAG Retrieval (ChromaDB + Optional Redis)
    # ------------------------------------------------------------------
    def rag_retrieval_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        if req is None:
            return {
                "rag_evidence": None,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="rag_retrieval_node",
                    node_status="skipped",
                ),
            }

        try:
            retriever = self._get_rag_retriever()
            if retriever is None:
                return {
                    "rag_evidence": None,
                    "execution_metadata": self._record_meta(
                        state,
                        node_name="rag_retrieval_node",
                        node_status="skipped",
                        warning="RAG retriever unavailable or disabled; continuing with authoritative SQLite evidence.",
                    ),
                }

            rag_res = self.cache.get_or_retrieve_rag(
                retriever,
                req.question,
                campaign_id=req.campaign_id,
                as_of=req.as_of,
                top_k=5,
                include_global_guidelines=True,
            )
            return {
                "rag_evidence": rag_res,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="rag_retrieval_node",
                    node_status="ok",
                    updates={"rag_match_count": len(rag_res.matches)},
                ),
            }
        except Exception as exc:
            return {
                "rag_evidence": None,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="rag_retrieval_node",
                    node_status="fallback",
                    warning=f"RAG retrieval failed non-fatally; using SQLite only: {exc}",
                ),
            }

    # ------------------------------------------------------------------
    # Node 4: Deterministic Confidence Assessment
    # ------------------------------------------------------------------
    def confidence_assessment_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        evidence = state.get("structured_evidence")
        brief = state.get("campaign_brief")
        assert req is not None and evidence is not None

        report: ConfidenceAssessmentReport = self.confidence_engine.assess(
            request=req,
            evidence=evidence,
            brief=brief,
        )
        return {
            "confidence_results": report,
            "execution_metadata": self._record_meta(
                state,
                node_name="confidence_assessment_node",
                node_status="ok",
                workflow_status="confidence_assessed",
                updates={
                    "fundable_candidate_count": len(report.fundable_candidates),
                    "blocked_candidate_count": len(report.blocked_candidates),
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 5: Creative Intelligence (Gemini Vision + Redis Cache + Fallback)
    # ------------------------------------------------------------------
    def creative_analysis_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        brief = state.get("campaign_brief")
        evidence = state.get("structured_evidence")
        confidence = state.get("confidence_results")
        assert req is not None and brief is not None and evidence is not None and confidence is not None

        try:
            creative_out = self.creative_analyzer.analyze_case_creatives(
                request=req,
                brief=brief,
                evidence=evidence,
                confidence_report=confidence,
            )
            return {
                "creative_analysis": creative_out,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="creative_analysis_node",
                    node_status="fallback" if creative_out.used_fallback else "ok",
                    updates={
                        "creative_cache_hits": creative_out.cache_hits,
                        "creative_cache_misses": creative_out.cache_misses,
                        "gemini_used_fallback": bool(
                            (state.get("execution_metadata") or {}).get("gemini_used_fallback")
                            or creative_out.used_fallback
                        ),
                    },
                    warning="; ".join(creative_out.warnings) if creative_out.warnings else None,
                ),
            }
        except Exception as exc:
            return {
                "creative_analysis": None,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="creative_analysis_node",
                    node_status="fallback",
                    updates={"gemini_used_fallback": True},
                    warning=f"Creative analysis failed cleanly; proceeding without Gemini creative recs: {exc}",
                ),
            }

    # ------------------------------------------------------------------
    # Node 6: Deterministic Budget Optimization
    # ------------------------------------------------------------------
    def budget_optimization_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        confidence = state.get("confidence_results")
        assert req is not None and confidence is not None

        opt_result: OptimizationResult = self.optimizer.optimize(
            request=req,
            report=confidence,
        )
        return {
            "optimization_result": opt_result,
            "execution_metadata": self._record_meta(
                state,
                node_name="budget_optimization_node",
                node_status="ok",
                workflow_status="budget_optimized",
                updates={
                    "allocation_count": len(opt_result.allocations),
                    "unallocated_budget_usd": opt_result.unallocated_budget_usd,
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 7: Deterministic Risk & Constraint Validation
    # ------------------------------------------------------------------
    def _assemble_draft_plan(
        self,
        *,
        req: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
        confidence: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        creative_recs: list[CreativeRecommendationItem],
    ) -> dict[str, Any]:
        # Build pre-cutoff decision_metrics, comparisons, and refs deterministically using a zero-alloc shell
        # so invalid optimization allocations are passed cleanly to RiskAndConstraintValidator.validate_plan().
        empty_opt = OptimizationResult(
            case_id=req.case_id,
            objective=req.objective,
            budget_usd=req.budget_usd,
            allocations=[],
            unallocated_budget_usd=RiskAndConstraintValidator._clean_number(float(req.budget_usd)),
        )
        base_verdict = RiskAndConstraintValidator.build_fallback_plan(
            request=req,
            evidence=evidence,
            report=confidence,
            optimization=empty_opt,
        )
        assert base_verdict.validated_plan is not None
        base = base_verdict.validated_plan

        refs = [r.model_dump(mode="json") for r in base.evidence_refs_json]
        seen_ids = {r["source_id"] for r in refs}
        for rec in creative_recs:
            if rec.source_id and rec.source_id not in seen_ids:
                seen_ids.add(rec.source_id)
                refs.append(
                    {
                        "source_id": rec.source_id,
                        "detail": f"Creative support for {rec.ad_variant_id or 'campaign'}: {rec.element}.",
                    }
                )

        alloc_dicts = [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope": {"scope_id": a.scope_id},
                "allocation_usd": a.allocation_usd,
            }
            for a in optimization.allocations
        ]

        return {
            "case_id": base.case_id,
            "allocations_json": alloc_dicts,
            "unallocated_budget_usd": optimization.unallocated_budget_usd,
            "decision_metrics_json": [m.model_dump(mode="json") for m in base.decision_metrics_json],
            "creative_recommendations_json": [r.model_dump(mode="json") for r in creative_recs],
            "comparisons_json": [c.model_dump(mode="json") for c in base.comparisons_json],
            "evidence_refs_json": refs,
            "rationale": base.rationale,
        }

    def risk_validation_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        evidence = state.get("structured_evidence")
        confidence = state.get("confidence_results")
        optimization = state.get("optimization_result")
        creative = state.get("creative_analysis")
        assert req is not None and evidence is not None and confidence is not None and optimization is not None

        creative_recs = list(creative.recommendations) if creative else []
        draft_plan = self._assemble_draft_plan(
            req=req,
            evidence=evidence,
            confidence=confidence,
            optimization=optimization,
            creative_recs=creative_recs,
        )
        verdict: ValidationResult = self.validator.validate_plan(
            raw_plan=draft_plan,
            request=req,
            evidence=evidence,
            report=confidence,
        )

        meta = dict(state.get("execution_metadata") or {})
        retries = int(meta.get("validation_retries", 0))
        max_retries = int(meta.get("max_validation_retries", 1))
        errors = list(state.get("errors") or [])

        if verdict.passed:
            return {
                "validation_result": verdict,
                "assembled_plan": verdict.validated_plan,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="risk_validation_node",
                    node_status="ok",
                    workflow_status="validated",
                ),
            }

        retries += 1
        issue_msgs = [f"VALIDATION_ERROR ({iss.code}): {iss.message}" for iss in verdict.errors]
        if retries > max_retries:
            errors.extend(issue_msgs)
            return {
                "validation_result": verdict,
                "assembled_plan": None,
                "errors": errors,
                "execution_metadata": self._record_meta(
                    state,
                    node_name="risk_validation_node",
                    node_status="rejected",
                    workflow_status="validation_failed",
                    updates={"validation_retries": retries},
                ),
            }

        return {
            "validation_result": verdict,
            "assembled_plan": None,
            "execution_metadata": self._record_meta(
                state,
                node_name="risk_validation_node",
                node_status="retrying",
                updates={"validation_retries": retries},
                warning=f"Validation retry {retries}/{max_retries}: " + "; ".join(issue_msgs),
            ),
        }

    # ------------------------------------------------------------------
    # Node 8: Grounded Advisory Explanation
    # ------------------------------------------------------------------
    def explanation_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        brief = state.get("campaign_brief")
        evidence = state.get("structured_evidence")
        confidence = state.get("confidence_results")
        optimization = state.get("optimization_result")
        rag_res = state.get("rag_evidence")
        creative = state.get("creative_analysis")
        assert (
            req is not None
            and brief is not None
            and evidence is not None
            and confidence is not None
            and optimization is not None
        )

        assembled = self.reasoner.explain_and_assemble(
            request=req,
            brief=brief,
            evidence=evidence,
            confidence_report=confidence,
            optimization=optimization,
            rag_result=rag_res,
            creative_output=creative,
        )

        # Enforce strict boundary preservation: optimization allocations, unallocated budget,
        # and deterministic decision metrics never change.
        baseline_verdict = self.validator.build_fallback_plan(
            request=req,
            evidence=evidence,
            report=confidence,
            optimization=optimization,
        )
        assert baseline_verdict.validated_plan is not None
        baseline_plan = baseline_verdict.validated_plan

        override_warning: str | None = None
        final_plan = assembled.plan
        final_validation = assembled.validation
        if (
            final_plan.allocations_json != baseline_plan.allocations_json
            or abs(float(final_plan.unallocated_budget_usd) - float(baseline_plan.unallocated_budget_usd)) > 1e-6
            or final_plan.decision_metrics_json != baseline_plan.decision_metrics_json
        ):
            override_warning = (
                "Rejected attempted override of deterministic allocations or decision metrics in explanation_node; "
                "restored verified Python outputs."
            )
            final_plan = baseline_plan
            final_validation = baseline_verdict

        warnings_list = list(assembled.reasoning.warnings)
        if override_warning:
            warnings_list.append(override_warning)

        return {
            "explanation": assembled.reasoning,
            "validation_result": final_validation,
            "assembled_plan": final_plan,
            "execution_metadata": self._record_meta(
                state,
                node_name="explanation_node",
                node_status="fallback" if assembled.reasoning.used_fallback else "ok",
                workflow_status="explained",
                updates={
                    "gemini_used_fallback": bool(
                        (state.get("execution_metadata") or {}).get("gemini_used_fallback")
                        or assembled.reasoning.used_fallback
                    )
                },
                warning="; ".join(warnings_list) if warnings_list else None,
            ),
        }

    # ------------------------------------------------------------------
    # Node 9: Final Structured Result Assembly
    # ------------------------------------------------------------------
    def final_result_node(self, state: GrowthOrbitGraphState) -> dict[str, Any]:
        req = state.get("parsed_request")
        raw_req = state.get("request")
        verdict = state.get("validation_result")
        plan = state.get("assembled_plan")
        errors = list(state.get("errors") or [])
        meta = dict(state.get("execution_metadata") or {})

        if verdict is not None and verdict.passed and plan is not None:
            final_dict = plan.model_dump(mode="json")
            status = "completed"
        else:
            # Safe deterministic zero-allocation fallback payload preserving CaseOutputPlan schema.
            if req is not None:
                case_id = req.case_id
                budget = req.budget_usd
            elif isinstance(raw_req, dict) and raw_req.get("case_id"):
                case_id = str(raw_req["case_id"]).strip() or "invalid_request"
                try:
                    budget = max(0.0, float(raw_req.get("budget_usd", 0.0)))
                except (TypeError, ValueError):
                    budget = 0.0
            else:
                case_id = "invalid_request"
                budget = 0.0

            confidence = state.get("confidence_results")
            decision_metrics: list[DecisionMetricItem] = []
            if confidence is not None:
                metric_cands = [c for c in confidence.candidates if c.scope_eligible] or confidence.candidates
                decision_metrics = [
                    DecisionMetricItem(
                        ad_variant_id=c.ad_variant_id,
                        scope=ScopeRef(scope_id=c.scope_id),
                        spend_usd=c.spend_usd,
                        qualifying_outcomes=c.qualifying_outcomes,
                        primary=OutputPrimaryMetric(
                            name=c.primary.name,
                            value=c.primary.value,
                            unit=c.primary.unit,
                            status=c.primary.status,
                        ),
                        secondary=OutputSecondaryMetric(
                            name=c.secondary.name,
                            value=c.secondary.value,
                            unit=c.secondary.unit,
                            status=c.secondary.status,
                            operator=c.secondary.operator,
                            limit=c.secondary.limit,
                            meets_limit=c.secondary.meets_limit,
                        ),
                    )
                    for c in metric_cands
                ]

            reason_msg = (
                "Safe fallback with zero allocations: " + "; ".join(errors)
                if errors
                else "Safe fallback with zero allocations due to incomplete workflow state."
            )
            safe_plan = CaseOutputPlan(
                case_id=case_id,
                allocations_json=[],
                unallocated_budget_usd=RiskAndConstraintValidator._clean_number(float(budget)),
                decision_metrics_json=decision_metrics,
                creative_recommendations_json=[],
                comparisons_json=[],
                evidence_refs_json=[],
                rationale=reason_msg,
            )
            final_dict = safe_plan.model_dump(mode="json")
            status = str(meta.get("status") or "failed")
            if status in {"initialized", "request_parsed", "evidence_retrieved", "confidence_assessed", "budget_optimized"}:
                status = "failed"

        return {
            "final_result": final_dict,
            "execution_metadata": self._record_meta(
                state,
                node_name="final_result_node",
                node_status="ok",
                workflow_status=status,
            ),
        }

    # ------------------------------------------------------------------
    # Conditional Routers
    # ------------------------------------------------------------------
    @staticmethod
    def _route_after_request_parser(state: GrowthOrbitGraphState) -> str:
        if state.get("parsed_request") is None:
            return "final_result_node"
        return "structured_evidence_node"

    @staticmethod
    def _route_after_structured_evidence(state: GrowthOrbitGraphState) -> str:
        evidence = state.get("structured_evidence")
        if evidence is None or not evidence.scopes or state.get("campaign_brief") is None:
            return "final_result_node"
        return "rag_retrieval_node"

    @staticmethod
    def _route_after_risk_validation(state: GrowthOrbitGraphState) -> str:
        verdict = state.get("validation_result")
        if verdict is not None and verdict.passed:
            return "explanation_node"
        meta = state.get("execution_metadata") or {}
        retries = int(meta.get("validation_retries", 0))
        max_retries = int(meta.get("max_validation_retries", 1))
        if retries <= max_retries:
            return "budget_optimization_node"
        return "final_result_node"

    # ------------------------------------------------------------------
    # Graph Compilation & Execution
    # ------------------------------------------------------------------
    def build_graph(self):
        """Construct and compile the LangGraph StateGraph."""
        builder = StateGraph(GrowthOrbitGraphState)

        builder.add_node("request_parser_node", self.request_parser_node)
        builder.add_node("structured_evidence_node", self.structured_evidence_node)
        builder.add_node("rag_retrieval_node", self.rag_retrieval_node)
        builder.add_node("confidence_assessment_node", self.confidence_assessment_node)
        builder.add_node("creative_analysis_node", self.creative_analysis_node)
        builder.add_node("budget_optimization_node", self.budget_optimization_node)
        builder.add_node("risk_validation_node", self.risk_validation_node)
        builder.add_node("explanation_node", self.explanation_node)
        builder.add_node("final_result_node", self.final_result_node)

        builder.add_edge(START, "request_parser_node")
        builder.add_conditional_edges(
            "request_parser_node",
            self._route_after_request_parser,
            {
                "structured_evidence_node": "structured_evidence_node",
                "final_result_node": "final_result_node",
            },
        )
        builder.add_conditional_edges(
            "structured_evidence_node",
            self._route_after_structured_evidence,
            {
                "rag_retrieval_node": "rag_retrieval_node",
                "final_result_node": "final_result_node",
            },
        )
        builder.add_edge("rag_retrieval_node", "confidence_assessment_node")
        builder.add_edge("confidence_assessment_node", "creative_analysis_node")
        builder.add_edge("creative_analysis_node", "budget_optimization_node")
        builder.add_edge("budget_optimization_node", "risk_validation_node")
        builder.add_conditional_edges(
            "risk_validation_node",
            self._route_after_risk_validation,
            {
                "explanation_node": "explanation_node",
                "budget_optimization_node": "budget_optimization_node",
                "final_result_node": "final_result_node",
            },
        )
        builder.add_edge("explanation_node", "final_result_node")
        builder.add_edge("final_result_node", END)

        return builder.compile()

    @property
    def app(self):
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def run_case(
        self,
        request: dict[str, Any] | MarketingRequestRecord,
        *,
        max_validation_retries: int = 1,
    ) -> GrowthOrbitGraphState:
        """Execute the full compiled LangGraph pipeline for one marketing request."""
        initial = create_initial_state(request, max_validation_retries=max_validation_retries)
        # Bound LangGraph recursion_limit defensively above legitimate retry paths.
        recursion_limit = max(25, 15 + 4 * max_validation_retries)
        return self.app.invoke(initial, config={"recursion_limit": recursion_limit})

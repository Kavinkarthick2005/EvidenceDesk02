"""Reusable evaluation runner for EvidenceDesk.

Orchestrates retrieval and generation evaluation workflows over versioned
evaluation datasets (e.g. Dataset V1), producing structured, versioned JSON reports
with separated measurements for:
1. Retrieval quality (Recall@k, MRR, FAR, CRR, threshold trade-offs).
2. Answer quality & abstention (Precision, Recall, False Abstention Rate, Answer Coverage).
3. Citation-reference validity (syntax vs. context existence verification).
4. Factual claim support (reference claim heuristics and negative constraint compliance).
5. Observational latency percentiles (mean, p50, p95).

Enforces strict security boundaries:
- Live model evaluation (Ollama, Sentence-Transformers) is strictly opt-in via allow_live_models=True.
- Never silently substitutes a mock provider for a requested live provider.
- Writes evaluation reports outside source-controlled fixtures by default (data/evaluation_reports).
"""

from collections.abc import Sequence
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import Settings, get_settings
from app.evaluation.generation import (
    GenerationCaseEvaluation,
    GenerationEvaluationMetrics,
    GenerationEvaluationReport,
    GenerationEvaluator,
)
from app.evaluation.retrieval import (
    RetrievalCaseEvaluation,
    RetrievalEvaluationMetrics,
    RetrievalEvaluationReport,
    RetrievalEvaluator,
    ThresholdTradeoffPoint,
)
from app.generation.interface import GenerationProvider
from app.generation.mock import DeterministicMockGenerator
from app.schemas.evaluation import EvaluationCase, EvaluationDataset
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# Default reports output directory (git-ignored and outside fixtures)
DEFAULT_REPORTS_DIR = Path("data") / "evaluation_reports"

# Default dataset path relative to repository
DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "tests"
    / "evaluation"
    / "evaluation_dataset_v1.json"
)

EvaluationMode = Literal["retrieval_only", "direct_generation", "end_to_end_qa", "full"]


# ==============================================================================
# Exceptions
# ==============================================================================


class EvaluationRunnerError(Exception):
    """Base exception for evaluation runner operational failures."""


class LiveModelEvaluationNotPermittedError(EvaluationRunnerError):
    """Raised when a live model provider is requested without explicit opt-in authorization."""


class DatasetNotFoundError(EvaluationRunnerError):
    """Raised when the specified evaluation dataset file cannot be located."""


class InvalidEvaluationConfigError(EvaluationRunnerError):
    """Raised when an evaluation configuration violates schema constraints."""


# ==============================================================================
# Typed Runner Schemas
# ==============================================================================


class ProviderInfo(BaseModel):
    """Identity, configuration, and execution status of active model providers."""

    model_config = ConfigDict(frozen=True)

    embedding_provider: str = Field(
        default="mock",
        description="Active embedding provider name ('mock', 'sentence_transformers', etc.).",
    )
    embedding_model: str = Field(
        default="mock-embed-v1",
        description="Model identifier of the embedding provider.",
    )
    generation_provider: str = Field(
        default="mock",
        description="Active generation provider name ('mock', 'ollama', etc.).",
    )
    generation_model: str = Field(
        default="mock-generator-v1",
        description="Model identifier of the generation provider.",
    )
    retrieval_strategy: str = Field(
        default="dense_only",
        description="Active retrieval strategy ('dense_only', 'lexical_only', 'hybrid_rrf').",
    )
    rrf_k: int | None = Field(
        default=None,
        description="RRF smoothing constant k applied when hybrid_rrf strategy is active.",
    )
    rrf_dense_weight: float | None = Field(
        default=None,
        description="Dense candidate weight applied during RRF fusion when hybrid_rrf is active.",
    )
    rrf_lexical_weight: float | None = Field(
        default=None,
        description="Lexical candidate weight applied during RRF fusion when hybrid_rrf is active.",
    )
    rerank: bool = Field(
        default=False,
        description="True if cross-encoder reranking was enabled.",
    )
    reranker_provider: str | None = Field(
        default=None,
        description="Reranker provider name ('mock', 'sentence_transformers', etc.) when reranking is enabled.",
    )
    reranker_model: str | None = Field(
        default=None,
        description="Model identifier of the reranker provider when reranking is enabled.",
    )
    fusion_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Score fusion alpha parameter applied when reranking with score fusion.",
    )
    reranker_abstention_threshold: float | None = Field(
        default=None,
        description="Raw cross-encoder logit threshold applied for Tier 1 coarse retrieval rejection, or None if gate was disabled.",
    )
    coarse_gate_enabled: bool = Field(
        default=False,
        description="True if Tier 1 retrieval coarse gate was enabled during evaluation.",
    )
    is_live: bool = Field(
        default=False,
        description="True if any active provider is an unmocked live model runtime.",
    )


class EvaluationFailure(BaseModel):
    """Diagnostic detail for a failed case execution or unhandled exception."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(description="Evaluation case ID that encountered a failure.")
    stage: str = Field(description="Processing stage during failure ('retrieval', 'generation', 'qa').")
    error_type: str = Field(description="Exception class name.")
    message: str = Field(description="Error message detailing the failure cause.")


class EvaluationSummary(BaseModel):
    """High-level metrics summary snapshot for rapid scannability."""

    model_config = ConfigDict(frozen=True)

    total_cases: int = Field(description="Total cases in the evaluated partition.")
    answerable_cases: int = Field(description="Number of answerable cases evaluated.")
    unanswerable_cases: int = Field(description="Number of unanswerable cases evaluated.")
    failed_cases: int = Field(default=0, description="Number of cases that failed with runtime errors.")

    # Retrieval metrics snapshot
    recall_at_1: float | None = Field(default=None, description="Recall@1 over answerables.")
    recall_at_3: float | None = Field(default=None, description="Recall@3 over answerables.")
    recall_at_5: float | None = Field(default=None, description="Recall@5 over answerables.")
    mrr: float | None = Field(default=None, description="Mean Reciprocal Rank over answerables.")
    retrieval_far: float | None = Field(default=None, description="False Acceptance Rate on unanswerables.")
    retrieval_crr: float | None = Field(default=None, description="Correct Rejection Rate on unanswerables.")
    retrieval_frr: float | None = Field(default=None, description="False Rejection Rate over answerables from coarse retrieval rejection.")

    # Generation & Abstention metrics snapshot
    abstention_precision: float | None = Field(default=None, description="Precision of abstention decisions.")
    abstention_recall: float | None = Field(default=None, description="Recall of unanswerable cases by abstention.")
    false_abstention_rate: float | None = Field(default=None, description="Rate of answerable queries incorrectly rejected.")
    answer_coverage: float | None = Field(default=None, description="Fraction of queries that received substantive answers.")
    citation_validity_rate: float | None = Field(default=None, description="Fraction of answers with valid citation markers.")
    claim_support_rate: float | None = Field(default=None, description="Heuristic support rate of reference claims.")
    full_claim_coverage_rate: float | None = Field(default=None, description="Fraction of cases where all claims were supported.")
    constraint_compliance_rate: float | None = Field(default=None, description="Compliance rate with negative forbidden constraints.")
    retrieval_failures_count: int | None = Field(default=None, description="Count of answerables failing due to empty retrieval.")

    # Latency snapshot
    mean_latency_seconds: float | None = Field(default=None, description="Mean per-query latency in seconds.")
    p50_latency_seconds: float | None = Field(default=None, description="Median per-query latency in seconds.")
    p95_latency_seconds: float | None = Field(default=None, description="95th percentile per-query latency in seconds.")


class EvaluationRunConfig(BaseModel):
    """Execution configuration for an evaluation runner run."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str | None = Field(
        default=None,
        description="Dataset identifier (resolved automatically if dataset or path is supplied).",
    )
    dataset_path: str | None = Field(
        default=None,
        description="Filesystem path to the versioned evaluation dataset JSON file.",
    )
    split: Literal["dev", "test", "full"] = Field(
        default="dev",
        description="Dataset partition: 'dev' for calibration, 'test' for held-out, 'full' for all cases.",
    )
    mode: EvaluationMode = Field(
        default="retrieval_only",
        description="Evaluation workflow mode ('retrieval_only', 'direct_generation', 'end_to_end_qa', 'full').",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Candidate retrieval limit k per query (1 to 50).",
    )
    acceptance_threshold: float = Field(
        default=0.55,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity threshold tau for unanswerable query rejection check (-1.0 to 1.0).",
    )
    service_score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional similarity score_threshold passed down to retrieval_service.",
    )
    sweep_thresholds: list[float] | None = Field(
        default=None,
        description="Optional sequence of similarity thresholds for computing FAR/FRR trade-off sweeps.",
    )
    retrieval_strategy: Literal["dense_only", "lexical_only", "hybrid_rrf"] = Field(
        default="dense_only",
        description="Retrieval strategy: 'dense_only', 'lexical_only', or 'hybrid_rrf'.",
    )
    rerank: bool = Field(
        default=False,
        description="Whether cross-encoder reranking is enabled over candidate chunks.",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
        description="RRF smoothing constant k (1 to 1000, default 60).",
    )
    rrf_dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=100.0,
        description="Dense candidate branch weight in RRF fusion (0.0 to 100.0, default 1.0).",
    )
    rrf_lexical_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=100.0,
        description="Lexical candidate branch weight in RRF fusion (0.0 to 100.0, default 1.0).",
    )
    reranker_provider: str = Field(
        default="none",
        description="Reranker provider name ('none', 'mock', 'sentence_transformers').",
    )
    reranker_model: str | None = Field(
        default=None,
        description="Cross-encoder model identifier when reranker is enabled.",
    )
    fusion_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional score fusion alpha parameter in [0.0, 1.0] combining normalized initial retrieval score with sigmoid cross-encoder score.",
    )
    reranker_abstention_threshold: float | None = Field(
        default=None,
        description="Optional raw cross-encoder logit threshold for Tier 1 coarse retrieval rejection. When set, candidates are rejected if max raw cross-encoder score < threshold.",
    )
    embedding_provider: str = Field(
        default="mock",
        description="Embedding provider name ('mock' or 'sentence_transformers').",
    )
    embedding_model: str | None = Field(
        default=None,
        description="Embedding model name or identifier.",
    )
    generation_provider: str = Field(
        default="mock",
        description="Generation provider name ('mock' or 'ollama').",
    )
    generation_model: str | None = Field(
        default=None,
        description="Generation model name or identifier.",
    )
    allow_live_models: bool = Field(
        default=False,
        description="Explicit authorization flag required to instantiate or evaluate unmocked live models.",
    )
    output_dir: str | None = Field(
        default=None,
        description="Directory to save output reports. Defaults to data/evaluation_reports outside fixtures.",
    )
    save_report: bool = Field(
        default=False,
        description="If True, automatically writes report JSON to disk upon run completion.",
    )
    fail_fast: bool = Field(
        default=False,
        description="If True, re-raises any unhandled exception on the first failing case.",
    )

    @field_validator("embedding_provider", "generation_provider", "reranker_provider")
    @classmethod
    def normalize_provider_name(cls, v: str) -> str:
        """Strip whitespace and lowercase provider names."""
        return v.strip().lower()

    @model_validator(mode="after")
    def validate_live_model_authorization(self) -> "EvaluationRunConfig":
        """Enforce that live model evaluation requires explicit opt-in authorization."""
        is_live_embedding = self.embedding_provider in ("sentence_transformers", "sentence-transformers")
        is_live_generation = self.generation_provider == "ollama"
        is_live_reranker = (
            self.rerank
            and self.reranker_provider in ("sentence_transformers", "sentence-transformers")
        )

        if (is_live_embedding or is_live_generation or is_live_reranker) and not self.allow_live_models:
            requested = []
            if is_live_embedding:
                requested.append(f"embedding_provider='{self.embedding_provider}'")
            if is_live_generation:
                requested.append(f"generation_provider='{self.generation_provider}'")
            if is_live_reranker:
                requested.append(f"reranker_provider='{self.reranker_provider}'")
            joined = ", ".join(requested)
            raise LiveModelEvaluationNotPermittedError(
                f"Live model evaluation requested ({joined}) but allow_live_models=False. "
                f"Live models require explicit authorization. Set allow_live_models=True to opt in."
            )
        return self

    @model_validator(mode="after")
    def validate_strategy_and_reranker_compatibility(self) -> "EvaluationRunConfig":
        """Validate retrieval strategy, reranker configuration, and threshold compatibility."""
        # 1. Reranking requires a configured reranker provider
        if self.rerank and self.reranker_provider in ("none", ""):
            raise InvalidEvaluationConfigError(
                "rerank=True was requested, but reranker_provider is 'none'. "
                "Specify a valid reranker provider (e.g., 'mock', 'sentence_transformers') when enabling reranking."
            )

        # 2. Score threshold cannot be applied when reranking is enabled
        if self.rerank and self.service_score_threshold is not None:
            raise InvalidEvaluationConfigError(
                "service_score_threshold is a cosine similarity threshold and cannot be applied when reranking is enabled. "
                "Omit service_score_threshold when evaluating reranked retrieval."
            )

        # 3. Score threshold cannot be applied to lexical_only or hybrid_rrf
        if self.retrieval_strategy in ("lexical_only", "hybrid_rrf") and self.service_score_threshold is not None:
            raise InvalidEvaluationConfigError(
                f"service_score_threshold is a cosine similarity threshold and cannot be applied to "
                f"'{self.retrieval_strategy}' retrieval. Omit service_score_threshold or use 'dense_only'."
            )

        # 4. Sweep thresholds are cosine similarity thresholds, valid only for dense_only without reranking
        if (self.rerank or self.retrieval_strategy != "dense_only") and self.sweep_thresholds is not None:
            raise InvalidEvaluationConfigError(
                f"sweep_thresholds represents cosine similarity thresholds and can only be evaluated for "
                f"'dense_only' retrieval without reranking (current: strategy='{self.retrieval_strategy}', rerank={self.rerank})."
            )

        # 5. Hybrid RRF requires at least one non-zero weight
        if self.retrieval_strategy == "hybrid_rrf":
            if self.rrf_dense_weight <= 0.0 and self.rrf_lexical_weight <= 0.0:
                raise InvalidEvaluationConfigError(
                    f"At least one of rrf_dense_weight ({self.rrf_dense_weight}) and "
                    f"rrf_lexical_weight ({self.rrf_lexical_weight}) must be strictly greater than 0.0."
                )

        # 6. Reranker abstention threshold requires reranking to be enabled
        if self.reranker_abstention_threshold is not None:
            if not self.rerank:
                raise InvalidEvaluationConfigError(
                    "reranker_abstention_threshold requires rerank=True. "
                    "Enable reranking when configuring a reranker coarse abstention threshold."
                )
            if (
                not isinstance(self.reranker_abstention_threshold, (int, float))
                or isinstance(self.reranker_abstention_threshold, bool)
                or not math.isfinite(self.reranker_abstention_threshold)
            ):
                raise InvalidEvaluationConfigError(
                    f"reranker_abstention_threshold must be a finite float or int, got {self.reranker_abstention_threshold}."
                )

        return self


class EvaluationRunReport(BaseModel):
    """Complete versioned evaluation report produced by an EvaluationRunner run."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = Field(default="1.0.0", description="Evaluation report schema semantic version.")
    run_id: str = Field(description="Unique UUID identifying this specific evaluation run.")
    timestamp: str = Field(description="ISO-8601 UTC timestamp of execution completion.")
    dataset_id: str = Field(description="Identifier of the evaluated dataset.")
    dataset_version: str | None = Field(default=None, description="Semantic version of the evaluated dataset.")
    split: str = Field(description="Dataset partition evaluated ('dev', 'test', or 'full').")
    mode: str = Field(description="Workflow mode evaluated ('retrieval_only', 'direct_generation', 'end_to_end_qa', 'full').")
    configuration: EvaluationRunConfig = Field(description="Complete execution configuration for reproducibility.")
    provider_info: ProviderInfo = Field(description="Resolved model provider identity and live runtime status.")
    summary: EvaluationSummary = Field(description="High-level metrics summary snapshot.")
    retrieval_report: RetrievalEvaluationReport | None = Field(
        default=None,
        description="Detailed retrieval evaluation report, if retrieval was evaluated.",
    )
    generation_report: GenerationEvaluationReport | None = Field(
        default=None,
        description="Detailed generation evaluation report, if generation was evaluated.",
    )
    failures: list[EvaluationFailure] = Field(
        default_factory=list,
        description="List of case-level execution failures or unhandled exceptions.",
    )
    duration_seconds: float = Field(description="Total wall-clock duration of the evaluation run in seconds.")

    def to_json(self, indent: int = 2) -> str:
        """Serialize report to a formatted UTF-8 JSON string."""
        return self.model_dump_json(indent=indent)

    def save(
        self,
        output_dir: Path | str | None = None,
        filename: str | None = None,
    ) -> Path:
        """Write evaluation report to disk outside source-controlled fixtures.

        Args:
            output_dir: Destination folder. Defaults to data/evaluation_reports.
            filename: Optional custom filename. Defaults to a standard versioned pattern.

        Returns:
            Resolved Path of the saved report file.
        """
        dest_dir = Path(output_dir) if output_dir else DEFAULT_REPORTS_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)

        if not filename:
            safe_split = self.split or "all"
            safe_mode = self.mode or "eval"
            safe_id = self.run_id[:8]
            safe_ds = self.dataset_id.replace("/", "_").replace(" ", "_")
            filename = f"eval_report_{safe_ds}_{safe_split}_{safe_mode}_{safe_id}.json"

        target_path = dest_dir / filename
        target_path.write_text(self.to_json(indent=2), encoding="utf-8")
        logger.info("Saved evaluation report to %s", target_path)
        return target_path


# ==============================================================================
# Reusable Evaluation Runner Engine
# ==============================================================================


class EvaluationRunner:
    """Reusable evaluation runner for EvidenceDesk.

    Executes retrieval and generation evaluations against structured datasets,
    enforcing explicit provider selection, separating metric layers, and
    producing versioned JSON reports.
    """

    def __init__(
        self,
        config: EvaluationRunConfig | None = None,
        dataset: EvaluationDataset | None = None,
        retrieval_service: Any | None = None,
        generation_provider: GenerationProvider | None = None,
        qa_service: Any | None = None,
        retrieval_evaluator: RetrievalEvaluator | None = None,
        generation_evaluator: GenerationEvaluator | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the EvaluationRunner.

        Args:
            config: Execution configuration. Defaults to EvaluationRunConfig().
            dataset: Optional pre-loaded EvaluationDataset instance.
            retrieval_service: Optional RetrievalService for live retrieval queries.
            generation_provider: Optional GenerationProvider for direct generation.
            qa_service: Optional QuestionAnsweringService for end-to-end QA.
            retrieval_evaluator: Reusable RetrievalEvaluator instance.
            generation_evaluator: Reusable GenerationEvaluator instance.
            settings: Optional application Settings.
        """
        self.config = config or EvaluationRunConfig()
        self.dataset = dataset
        self.retrieval_service = retrieval_service
        self.generation_provider = generation_provider
        self.qa_service = qa_service
        self.settings = settings or get_settings()

        # Initialize or inject evaluators
        self.retrieval_evaluator = retrieval_evaluator or RetrievalEvaluator(
            default_top_k=self.config.top_k,
            default_acceptance_threshold=self.config.acceptance_threshold,
        )
        self.generation_evaluator = generation_evaluator or GenerationEvaluator()

        # Verify live model safety if live providers were directly injected
        self._verify_injected_providers()

        # If reranking requested and retrieval_service injected without reranker, wire resolved reranker
        if self.config.rerank and self.retrieval_service is not None:
            if getattr(self.retrieval_service, "reranker", None) is None:
                self.retrieval_service.reranker = self._resolve_reranker()

        if self.config.rerank and self.qa_service is not None:
            qa_retrieval_svc = getattr(self.qa_service, "retrieval_service", None)
            if qa_retrieval_svc is not None and getattr(qa_retrieval_svc, "reranker", None) is None:
                qa_retrieval_svc.reranker = self._resolve_reranker()

    def _verify_injected_providers(self) -> None:
        """Ensure directly injected providers do not bypass allow_live_models=False."""
        if not self.config.allow_live_models:
            # Check generation provider
            if self.generation_provider is not None:
                cls_name = self.generation_provider.__class__.__name__
                if cls_name == "OllamaGenerationProvider":
                    raise LiveModelEvaluationNotPermittedError(
                        "Injected live OllamaGenerationProvider but allow_live_models=False. "
                        "Live model evaluation requires explicit authorization."
                    )
            # Check QA service provider
            if self.qa_service is not None:
                gen_p = getattr(self.qa_service, "generation_provider", None)
                if gen_p is not None and gen_p.__class__.__name__ == "OllamaGenerationProvider":
                    raise LiveModelEvaluationNotPermittedError(
                        "Injected QA service uses live OllamaGenerationProvider but allow_live_models=False."
                    )
                qa_retrieval = getattr(self.qa_service, "retrieval_service", None)
                if qa_retrieval is not None:
                    emb_p = getattr(qa_retrieval, "embedding_provider", None)
                    if emb_p is not None and emb_p.__class__.__name__ == "SentenceTransformersEmbeddingProvider":
                        raise LiveModelEvaluationNotPermittedError(
                            "Injected QA service uses live SentenceTransformersEmbeddingProvider but allow_live_models=False."
                        )
                    reranker_p = getattr(qa_retrieval, "reranker", None)
                    if (
                        reranker_p is not None
                        and reranker_p.__class__.__name__ == "SentenceTransformersCrossEncoderProvider"
                    ):
                        raise LiveModelEvaluationNotPermittedError(
                            "Injected QA service uses live SentenceTransformersCrossEncoderProvider "
                            "but allow_live_models=False."
                        )
            # Check retrieval service embedding provider and reranker
            if self.retrieval_service is not None:
                emb_p = getattr(self.retrieval_service, "embedding_provider", None)
                if emb_p is not None and emb_p.__class__.__name__ == "SentenceTransformersEmbeddingProvider":
                    raise LiveModelEvaluationNotPermittedError(
                        "Injected retrieval service uses live SentenceTransformersEmbeddingProvider "
                        "but allow_live_models=False."
                    )
                reranker_p = getattr(self.retrieval_service, "reranker", None)
                if (
                    reranker_p is not None
                    and reranker_p.__class__.__name__ == "SentenceTransformersCrossEncoderProvider"
                ):
                    raise LiveModelEvaluationNotPermittedError(
                        "Injected retrieval service uses live SentenceTransformersCrossEncoderProvider "
                        "but allow_live_models=False."
                    )

    def load_dataset(self, path: Path | str | None = None) -> EvaluationDataset:
        """Load an EvaluationDataset from JSON on disk.

        Args:
            path: Optional filesystem path. Defaults to config.dataset_path or DEFAULT_DATASET_PATH.

        Returns:
            Validated EvaluationDataset instance.

        Raises:
            DatasetNotFoundError: If the target dataset file does not exist.
        """
        target_path: Path
        if path:
            target_path = Path(path)
        elif self.config.dataset_path:
            target_path = Path(self.config.dataset_path)
        else:
            target_path = DEFAULT_DATASET_PATH

        if not target_path.exists():
            raise DatasetNotFoundError(
                f"Evaluation dataset file not found at '{target_path.resolve()}'. "
                f"Verify path or provide an explicit dataset."
            )

        try:
            content = target_path.read_text(encoding="utf-8")
            return EvaluationDataset.model_validate_json(content)
        except Exception as exc:
            raise InvalidEvaluationConfigError(
                f"Failed to parse evaluation dataset from '{target_path}': {exc}"
            ) from exc

    def _resolve_generation_provider(self) -> GenerationProvider:
        """Resolve generation provider according to configuration and safety constraints."""
        if self.generation_provider is not None:
            return self.generation_provider

        prov = self.config.generation_provider
        if prov in ("mock", "deterministic_mock"):
            model_id = self.config.generation_model or "mock-generator-v1"
            return DeterministicMockGenerator(model_id=model_id)

        if prov == "ollama":
            if not self.config.allow_live_models:
                raise LiveModelEvaluationNotPermittedError(
                    "Ollama provider requested but allow_live_models=False."
                )
            from app.generation.ollama import OllamaGenerationProvider

            model_id = self.config.generation_model or "qwen3:4b"
            return OllamaGenerationProvider(
                base_url=self.settings.OLLAMA_BASE_URL,
                model_id=model_id,
                timeout=self.settings.OLLAMA_TIMEOUT_SECONDS,
            )

        raise InvalidEvaluationConfigError(f"Unsupported generation_provider '{prov}'.")

    def _resolve_qa_service(self) -> Any:
        """Resolve QuestionAnsweringService according to configuration."""
        if self.qa_service is not None:
            return self.qa_service

        if self.retrieval_service is None:
            raise EvaluationRunnerError(
                "Cannot construct QuestionAnsweringService: retrieval_service was not provided."
            )

        from app.services.qa import QuestionAnsweringService

        gen_provider = self._resolve_generation_provider()
        return QuestionAnsweringService(
            retrieval_service=self.retrieval_service,
            generation_provider=gen_provider,
            settings=self.settings,
        )

    def _resolve_reranker(self) -> Any:
        """Resolve cross-encoder reranker provider according to configuration."""
        if not self.config.rerank:
            return None

        prov = self.config.reranker_provider
        if prov in ("mock", "deterministic_mock"):
            from app.reranking.interface import RerankerConfig
            from app.reranking.mock import DeterministicMockReranker

            model_name = self.config.reranker_model or "mock-reranker-v1"
            return DeterministicMockReranker(
                config=RerankerConfig(
                    model_name=model_name,
                    top_n=self.config.top_k,
                    fusion_alpha=self.config.fusion_alpha,
                ),
                model_id=model_name,
            )

        if prov in ("sentence_transformers", "sentence-transformers"):
            if not self.config.allow_live_models:
                raise LiveModelEvaluationNotPermittedError(
                    "SentenceTransformers cross-encoder reranker requested but allow_live_models=False."
                )
            from app.reranking.cross_encoder import SentenceTransformersCrossEncoderProvider
            from app.reranking.interface import RerankerConfig

            model_name = self.config.reranker_model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
            return SentenceTransformersCrossEncoderProvider(
                config=RerankerConfig(
                    model_name=model_name,
                    top_n=self.config.top_k,
                    fusion_alpha=self.config.fusion_alpha,
                )
            )

        raise InvalidEvaluationConfigError(f"Unsupported reranker_provider '{prov}'.")

    def _build_provider_info(
        self,
        generation_provider: GenerationProvider | None = None,
    ) -> ProviderInfo:
        """Assemble active provider identity and live runtime status."""
        # Embedding provider info
        emb_prov = self.config.embedding_provider
        emb_model = self.config.embedding_model or (
            "BAAI/bge-small-en-v1.5" if emb_prov in ("sentence_transformers", "sentence-transformers") else "mock-embed-v1"
        )
        if self.retrieval_service is not None:
            active_emb = getattr(self.retrieval_service, "embedding_provider", None)
            if active_emb is not None:
                emb_model = getattr(active_emb, "model_id", emb_model)
                cls_name = active_emb.__class__.__name__
                if "SentenceTransformers" in cls_name:
                    emb_prov = "sentence_transformers"
                elif "Mock" in cls_name:
                    emb_prov = "mock"

        # Generation provider info
        gen_prov = self.config.generation_provider
        gen_model = self.config.generation_model or (
            "qwen3:4b" if gen_prov == "ollama" else "mock-generator-v1"
        )
        if generation_provider is not None:
            gen_model = getattr(generation_provider, "model_id", gen_model)
            cls_name = generation_provider.__class__.__name__
            if "Ollama" in cls_name:
                gen_prov = "ollama"
            elif "Mock" in cls_name:
                gen_prov = "mock"
        elif self.qa_service is not None:
            active_gen = getattr(self.qa_service, "generation_provider", None)
            if active_gen is not None:
                gen_model = getattr(active_gen, "model_id", gen_model)
                cls_name = active_gen.__class__.__name__
                if "Ollama" in cls_name:
                    gen_prov = "ollama"
                elif "Mock" in cls_name:
                    gen_prov = "mock"

        # Reranker provider info
        reranker_prov: str | None = None
        reranker_model: str | None = None
        if self.config.rerank:
            reranker_prov = self.config.reranker_provider
            reranker_model = self.config.reranker_model or (
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
                if reranker_prov in ("sentence_transformers", "sentence-transformers")
                else "mock-reranker-v1"
            )
            active_reranker = None
            if self.retrieval_service is not None:
                active_reranker = getattr(self.retrieval_service, "reranker", None)
            elif self.qa_service is not None:
                qa_retrieval = getattr(self.qa_service, "retrieval_service", None)
                if qa_retrieval is not None:
                    active_reranker = getattr(qa_retrieval, "reranker", None)

            if active_reranker is not None:
                reranker_model = getattr(active_reranker, "model_id", reranker_model)
                cls_name = active_reranker.__class__.__name__
                if "SentenceTransformers" in cls_name:
                    reranker_prov = "sentence_transformers"
                elif "Mock" in cls_name:
                    reranker_prov = "mock"

        is_live_reranker = (
            self.config.rerank
            and reranker_prov in ("sentence_transformers", "sentence-transformers")
        )
        is_live = (
            emb_prov in ("sentence_transformers", "sentence-transformers")
            or gen_prov == "ollama"
            or is_live_reranker
        )

        return ProviderInfo(
            embedding_provider=emb_prov,
            embedding_model=emb_model,
            generation_provider=gen_prov,
            generation_model=gen_model,
            retrieval_strategy=self.config.retrieval_strategy,
            rrf_k=self.config.rrf_k if self.config.retrieval_strategy == "hybrid_rrf" else None,
            rrf_dense_weight=self.config.rrf_dense_weight if self.config.retrieval_strategy == "hybrid_rrf" else None,
            rrf_lexical_weight=self.config.rrf_lexical_weight if self.config.retrieval_strategy == "hybrid_rrf" else None,
            rerank=self.config.rerank,
            reranker_provider=reranker_prov,
            reranker_model=reranker_model,
            fusion_alpha=self.config.fusion_alpha if self.config.rerank else None,
            is_live=is_live,
        )

    def _filter_cases_by_split(
        self,
        cases: Sequence[EvaluationCase],
        split: str,
    ) -> list[EvaluationCase]:
        """Filter a list of cases strictly according to the configured partition."""
        if split == "full":
            return list(cases)
        if split in ("dev", "test"):
            return [c for c in cases if c.split == split]
        raise InvalidEvaluationConfigError(
            f"Invalid split '{split}'. Permitted values: 'dev', 'test', 'full'."
        )

    def _compute_summary(
        self,
        cases: Sequence[EvaluationCase],
        retrieval_report: RetrievalEvaluationReport | None,
        generation_report: GenerationEvaluationReport | None,
        failures: list[EvaluationFailure],
    ) -> EvaluationSummary:
        """Synthesize high-level metrics summary snapshot."""
        total = len(cases)
        ans_count = sum(1 for c in cases if c.answerable)
        unans_count = total - ans_count

        # Retrieval metrics
        r_at_1: float | None = None
        r_at_3: float | None = None
        r_at_5: float | None = None
        mrr: float | None = None
        far: float | None = None
        crr: float | None = None
        if retrieval_report is not None:
            rm = retrieval_report.metrics
            r_at_1 = rm.recall_at_1
            r_at_3 = rm.recall_at_3
            r_at_5 = rm.recall_at_5
            mrr = rm.mrr
            far = rm.false_accept_rate
            crr = rm.correct_reject_rate

        # Generation metrics
        abst_prec: float | None = None
        abst_rec: float | None = None
        far_abst: float | None = None
        coverage: float | None = None
        cit_validity: float | None = None
        claim_support: float | None = None
        full_coverage: float | None = None
        constraint_comp: float | None = None
        retrieval_fails: int | None = None
        mean_lat: float | None = None
        p50_lat: float | None = None
        p95_lat: float | None = None

        if generation_report is not None:
            gm = generation_report.metrics
            abst_prec = gm.abstention_precision
            abst_rec = gm.abstention_recall
            far_abst = gm.false_abstention_rate
            coverage = gm.answer_coverage
            cit_validity = gm.citation_validity_rate
            claim_support = gm.claim_support_rate
            full_coverage = gm.full_claim_coverage_rate
            constraint_comp = gm.constraint_compliance_rate
            retrieval_fails = gm.retrieval_failures_count
            mean_lat = gm.mean_latency_seconds
            p50_lat = gm.p50_latency_seconds
            p95_lat = gm.p95_latency_seconds

        return EvaluationSummary(
            total_cases=total,
            answerable_cases=ans_count,
            unanswerable_cases=unans_count,
            failed_cases=len(failures),
            recall_at_1=r_at_1,
            recall_at_3=r_at_3,
            recall_at_5=r_at_5,
            mrr=mrr,
            retrieval_far=far,
            retrieval_crr=crr,
            abstention_precision=abst_prec,
            abstention_recall=abst_rec,
            false_abstention_rate=far_abst,
            answer_coverage=coverage,
            citation_validity_rate=cit_validity,
            claim_support_rate=claim_support,
            full_claim_coverage_rate=full_coverage,
            constraint_compliance_rate=constraint_comp,
            retrieval_failures_count=retrieval_fails,
            mean_latency_seconds=mean_lat,
            p50_latency_seconds=p50_lat,
            p95_latency_seconds=p95_lat,
        )

    def run(
        self,
        dataset: EvaluationDataset | None = None,
        cases: Sequence[EvaluationCase] | None = None,
        cases_with_candidates: Sequence[tuple[EvaluationCase | dict[str, Any], Sequence[RetrievedChunk]]] | None = None,
        output_dir: Path | str | None = None,
    ) -> EvaluationRunReport:
        """Execute the configured evaluation run.

        Args:
            dataset: Optional explicit EvaluationDataset. If omitted, uses self.dataset
                or loads from config.dataset_path / DEFAULT_DATASET_PATH.
            cases: Optional explicit sequence of EvaluationCase objects.
            cases_with_candidates: Optional pre-retrieved candidate chunks for offline retrieval evaluation.
            output_dir: Optional custom output directory for report JSON.

        Returns:
            Structured EvaluationRunReport containing metrics, per-case results, and latency diagnostics.

        Raises:
            EvaluationRunnerError: If required services or datasets are missing or invalid.
            LiveModelEvaluationNotPermittedError: If live model evaluation is attempted without authorization.
        """
        t_start = time.perf_counter()
        failures: list[EvaluationFailure] = []

        # 1. Resolve cases and dataset identity
        eval_dataset: EvaluationDataset | None = None
        eval_cases: list[EvaluationCase] = []
        dataset_id: str
        dataset_version: str | None = None

        if cases_with_candidates is not None:
            # Fixture candidate evaluation
            raw_cases = [item[0] for item in cases_with_candidates]
            eval_cases = [c for c in raw_cases if isinstance(c, EvaluationCase)]
            dataset_id = self.config.dataset_id or "fixture-candidate-benchmark"
        elif cases is not None:
            eval_cases = self._filter_cases_by_split(list(cases), self.config.split)
            dataset_id = self.config.dataset_id or (cases[0].dataset_id if cases else "custom-cases")
        else:
            eval_dataset = dataset or self.dataset or self.load_dataset()
            dataset_id = self.config.dataset_id or eval_dataset.dataset_id
            dataset_version = eval_dataset.version
            eval_cases = self._filter_cases_by_split(eval_dataset.cases, self.config.split)

        if not eval_cases and cases_with_candidates is None:
            raise EvaluationRunnerError(
                f"No evaluation cases found for split '{self.config.split}' in dataset '{dataset_id}'."
            )

        logger.info(
            "Starting evaluation run: dataset_id=%s, split=%s, mode=%s, cases_count=%d",
            dataset_id,
            self.config.split,
            self.config.mode,
            len(eval_cases) if eval_cases else len(cases_with_candidates or []),
        )

        # 2. Execute according to configured mode
        retrieval_report: RetrievalEvaluationReport | None = None
        generation_report: GenerationEvaluationReport | None = None
        active_gen_provider: GenerationProvider | None = None

        mode = self.config.mode

        # Construct RRFConfig if hybrid_rrf strategy is active
        rrf_config = None
        if self.config.retrieval_strategy == "hybrid_rrf":
            from app.services.fusion import RRFConfig

            rrf_config = RRFConfig(
                k=self.config.rrf_k,
                dense_weight=self.config.rrf_dense_weight,
                lexical_weight=self.config.rrf_lexical_weight,
            )

        # Stage A: Retrieval Evaluation (retrieval_only or full)
        if mode in ("retrieval_only", "full"):
            try:
                if cases_with_candidates is not None:
                    retrieval_report = self.retrieval_evaluator.evaluate_cases(
                        cases_with_candidates=cases_with_candidates,
                        top_k=self.config.top_k,
                        acceptance_threshold=self.config.acceptance_threshold,
                        dataset_id=dataset_id,
                        split=self.config.split,
                        sweep_thresholds=self.config.sweep_thresholds,
                        reranker_abstention_threshold=self.config.reranker_abstention_threshold,
                    )
                elif self.retrieval_service is not None:
                    retrieval_report = self.retrieval_evaluator.evaluate_retrieval_service(
                        retrieval_service=self.retrieval_service,
                        cases=eval_cases,
                        top_k=self.config.top_k,
                        acceptance_threshold=self.config.acceptance_threshold,
                        service_score_threshold=self.config.service_score_threshold,
                        dataset_id=dataset_id,
                        split=self.config.split,
                        sweep_thresholds=self.config.sweep_thresholds,
                        strategy=self.config.retrieval_strategy,
                        rerank=self.config.rerank,
                        rrf_config=rrf_config,
                        fusion_alpha=self.config.fusion_alpha,
                        reranker_abstention_threshold=self.config.reranker_abstention_threshold,
                    )
                else:
                    raise EvaluationRunnerError(
                        f"Evaluation mode '{mode}' requires either retrieval_service or "
                        f"cases_with_candidates to be provided."
                    )
            except Exception as exc:
                if self.config.fail_fast:
                    raise
                logger.error("Retrieval evaluation encountered an unhandled exception: %s", exc)
                failures.append(
                    EvaluationFailure(
                        case_id="all",
                        stage="retrieval",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )

        # Stage B: Generation Evaluation (direct_generation, end_to_end_qa, or full)
        if mode == "direct_generation":
            try:
                active_gen_provider = self._resolve_generation_provider()
                generation_report = self.generation_evaluator.evaluate_direct_generation(
                    generation_provider=active_gen_provider,
                    cases=eval_cases,
                    dataset_id=dataset_id,
                    split=self.config.split,
                )
            except Exception as exc:
                if self.config.fail_fast:
                    raise
                logger.error("Direct generation evaluation encountered an exception: %s", exc)
                failures.append(
                    EvaluationFailure(
                        case_id="all",
                        stage="generation",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )

        elif mode in ("end_to_end_qa", "full"):
            try:
                qa_svc = self._resolve_qa_service()
                active_gen_provider = getattr(qa_svc, "generation_provider", None)
                generation_report = self.generation_evaluator.evaluate_qa_service(
                    qa_service=qa_svc,
                    cases=eval_cases,
                    top_k=self.config.top_k,
                    score_threshold=self.config.service_score_threshold,
                    dataset_id=dataset_id,
                    split=self.config.split,
                    strategy=self.config.retrieval_strategy,
                    rerank=self.config.rerank,
                    rrf_config=rrf_config,
                    fusion_alpha=self.config.fusion_alpha,
                    reranker_abstention_threshold=self.config.reranker_abstention_threshold,
                )
            except Exception as exc:
                if self.config.fail_fast:
                    raise
                logger.error("QA evaluation encountered an exception: %s", exc)
                failures.append(
                    EvaluationFailure(
                        case_id="all",
                        stage="qa",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )

        # 3. Assemble provider metadata and summary
        provider_info = self._build_provider_info(active_gen_provider)
        summary = self._compute_summary(
            cases=eval_cases,
            retrieval_report=retrieval_report,
            generation_report=generation_report,
            failures=failures,
        )

        duration = round(time.perf_counter() - t_start, 4)

        report = EvaluationRunReport(
            schema_version="1.0.0",
            run_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            split=self.config.split,
            mode=mode,
            configuration=self.config,
            provider_info=provider_info,
            summary=summary,
            retrieval_report=retrieval_report,
            generation_report=generation_report,
            failures=failures,
            duration_seconds=duration,
        )

        # 4. Save report if requested
        if self.config.save_report or output_dir:
            report.save(output_dir=output_dir or self.config.output_dir)

        return report

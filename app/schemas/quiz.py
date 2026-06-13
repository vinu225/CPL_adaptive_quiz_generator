"""
Pydantic models for quiz request / response payloads and adaptive state.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────

class Difficulty(str, Enum):
    """Quiz difficulty levels."""
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


# ── Upload ───────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Returned after a file is successfully uploaded and indexed."""
    session_id: str = Field(..., description="Unique session identifier")
    filename: str = Field(..., description="Original filename")
    num_chunks: int = Field(..., description="Number of text chunks created")
    status: str = Field(default="indexed", description="Processing status")
    warnings: list[str] = Field(
        default_factory=list,
        description="Any warnings generated during parsing (e.g. empty pages)",
    )


# ── Quiz Generation ─────────────────────────────────────────────────────────

class QuizRequest(BaseModel):
    """Request body to generate a quiz from indexed notes."""
    session_id: str = Field(..., description="Session whose notes to quiz on")
    topic: Optional[str] = Field(
        default=None,
        description="Optional topic filter to narrow question generation",
    )
    difficulty: Difficulty = Field(
        default=Difficulty.MEDIUM,
        description="Desired difficulty level",
    )
    num_questions: int = Field(
        default=5, ge=1, le=20,
        description="Number of questions to generate (1-20)",
    )


class QuizOption(BaseModel):
    """A single answer option within a multiple-choice question."""
    label: str = Field(..., description="Option label (A, B, C, or D)")
    text: str = Field(..., description="Option text")


class SourceRefSchema(BaseModel):
    """Source reference citation for a question."""
    type: str = Field(..., description="pdf or video")
    name: str = Field(..., description="Name of the source document")
    url: Optional[str] = Field(None, description="URL of the source file")
    page: Optional[int] = Field(None, description="Page number of the source chunk")
    excerpt: Optional[str] = Field(None, description="Short excerpt text from source")


class QuizQuestion(BaseModel):
    """A single quiz question with answer options and metadata."""
    question_id: str = Field(..., description="Unique question identifier")
    question: str = Field(..., description="The question text")
    options: list[QuizOption] = Field(..., description="Answer choices (A-D)")
    correct_answer: str = Field(
        ..., description="Label of the correct option (e.g. 'B')"
    )
    explanation: str = Field(
        ..., description="Explanation of why the correct answer is right"
    )
    difficulty: Difficulty = Field(..., description="Difficulty of this question")
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="IDs of the source chunks used to generate this question",
    )
    source: Optional[SourceRefSchema] = Field(
        None, description="Detailed source citation information for frontend"
    )


class QuizMetadata(BaseModel):
    """Metadata about the quiz generation process."""
    total_chunks_searched: int = Field(
        ..., description="Number of chunks considered during retrieval"
    )
    retrieval_method: str = Field(
        default="hybrid_rrf_mmr",
        description="Retrieval strategy used",
    )
    model_used: str = Field(..., description="LLM model identifier")


class QuizResponse(BaseModel):
    """Complete quiz returned to the client."""
    session_id: str
    questions: list[QuizQuestion]
    metadata: QuizMetadata


# ── Adaptive Engine ──────────────────────────────────────────────────────────

class PerformanceSubmission(BaseModel):
    """A single answer submission for the adaptive engine."""
    session_id: str
    question_id: str
    selected_answer: str = Field(
        ..., description="The label the user selected (e.g. 'C')"
    )
    is_correct: bool
    time_taken_seconds: Optional[float] = Field(
        default=None, ge=0,
        description="Seconds the user spent on this question",
    )


class PerformanceRecord(BaseModel):
    """Internal record stored per answered question."""
    question_id: str
    difficulty: Difficulty
    is_correct: bool
    time_taken_seconds: Optional[float] = None


class AdaptiveState(BaseModel):
    """Current adaptive-learning state for a session."""
    session_id: str
    current_difficulty: Difficulty = Difficulty.MEDIUM
    total_answered: int = 0
    accuracy_by_difficulty: dict[str, float] = Field(
        default_factory=dict,
        description="Rolling accuracy (0-1) per difficulty level",
    )
    recommended_difficulty: Difficulty = Difficulty.MEDIUM
    history: list[PerformanceRecord] = Field(
        default_factory=list,
        description="Full answer history",
    )


# ── Q&A (Ask a Question) ────────────────────────────────────────────────────

class AskRequest(BaseModel):
    """Request body to ask a question about the uploaded document."""
    session_id: str = Field(..., description="Session whose document to query")
    question: str = Field(
        ..., min_length=3, max_length=1000,
        description="The student's question",
    )


class SourceReference(BaseModel):
    """A source chunk cited in the answer."""
    page_numbers: list[int] = Field(
        ..., description="PDF page numbers this chunk spans",
    )
    chunk_id: str = Field(..., description="Chunk identifier")
    snippet: str = Field(
        ..., description="Short text excerpt from the source chunk",
    )


class AskResponse(BaseModel):
    """AI-generated answer with source citations."""
    session_id: str
    question: str
    answer: str = Field(..., description="AI-generated answer based on the document")
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunks used to generate the answer, with page numbers",
    )
    model_used: str = Field(..., description="LLM model identifier")

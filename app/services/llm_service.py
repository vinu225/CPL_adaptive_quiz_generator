"""
Gemini LLM service for quiz generation.

Uses the Google GenAI SDK with structured JSON output (response_schema)
to guarantee well-formed quiz payloads.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Optional

from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from app.core.config import get_settings
from app.schemas.quiz import (
    AskResponse,
    Difficulty,
    QuizMetadata,
    QuizOption,
    QuizQuestion,
    QuizResponse,
    SourceReference,
)
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


# ── Internal response schema for Gemini structured output ────────────────────
# We define a simpler Pydantic model here that Gemini will populate,
# then map it into our richer QuizResponse.


class _LLMQuizOption(BaseModel):
    label: str
    text: str


class _LLMQuizQuestion(BaseModel):
    question: str
    options: list[_LLMQuizOption]
    correct_answer: str = Field(description="Label of the correct option (A, B, C, or D)")
    explanation: str
    cited_chunk_id: Optional[str] = Field(
        None,
        description="The Chunk ID of the single primary source chunk from the context used to generate this question."
    )


class _LLMQuizOutput(BaseModel):
    questions: list[_LLMQuizQuestion]


class _LLMAnswerOutput(BaseModel):
    """Structured output for Q&A answers."""
    answer: str = Field(description="The comprehensive answer to the question")
    cited_chunk_ids: list[str] = Field(
        description="IDs of chunks used to compose the answer",
    )



# ── Service ──────────────────────────────────────────────────────────────────

class LLMService:
    """Gemini-backed quiz generator."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self._model = settings.GEMINI_MODEL
        logger.info("Gemini client initialised (model=%s)", self._model)

    async def generate_quiz(
        self,
        context_chunks: list[RetrievedChunk],
        difficulty: Difficulty,
        num_questions: int,
        session_id: str,
        topic: Optional[str] = None,
        total_chunks_searched: int = 0,
        filename: str = "document.pdf",
    ) -> QuizResponse:
        """
        Generate a quiz from retrieved context chunks.

        Parameters
        ----------
        context_chunks : list[RetrievedChunk]
            Retrieved chunks providing the knowledge base.
        difficulty : Difficulty
            Desired difficulty level.
        num_questions : int
            Number of questions to generate.
        session_id : str
            Session identifier for the response.
        topic : str, optional
            Topic filter to narrow generation.
        total_chunks_searched : int
            Metadata: how many chunks were considered.
        filename : str
            The name of the uploaded document file.

        Returns
        -------
        QuizResponse
        """
        prompt = self._build_prompt(
            context_chunks, difficulty, num_questions, topic,
        )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_LLMQuizOutput,
                    temperature=0.7,
                ),
            )

            # Parse structured output
            llm_output = self._parse_response(response)

        except Exception as exc:
            logger.error("Gemini generation failed: %s", exc)
            raise RuntimeError(f"LLM quiz generation failed: {exc}") from exc

        # Map to our full schema
        from app.schemas.quiz import SourceRefSchema
        chunk_ids = [c.chunk_id for c in context_chunks]
        chunk_map = {c.chunk_id: c for c in context_chunks}

        questions = []
        for q in llm_output.questions[:num_questions]:
            cited_chunk = None
            if q.cited_chunk_id and q.cited_chunk_id in chunk_map:
                cited_chunk = chunk_map[q.cited_chunk_id]
            elif context_chunks:
                # Default fallback to the first retrieved chunk
                cited_chunk = context_chunks[0]

            source_ref = None
            if cited_chunk:
                raw_pages = cited_chunk.metadata.get("page_numbers", "1")
                if isinstance(raw_pages, str) and raw_pages:
                    try:
                        page = int(raw_pages.split(",")[0])
                    except ValueError:
                        page = 1
                elif isinstance(raw_pages, list) and raw_pages:
                    page = raw_pages[0]
                else:
                    page = 1

                source_ref = SourceRefSchema(
                    type="pdf",
                    name=filename,
                    url=f"/static/{filename}",
                    page=page,
                    excerpt=cited_chunk.text,
                )

            questions.append(
                QuizQuestion(
                    question_id=f"q_{uuid.uuid4().hex[:8]}",
                    question=q.question,
                    options=[
                        QuizOption(label=o.label, text=o.text) for o in q.options
                    ],
                    correct_answer=q.correct_answer,
                    explanation=q.explanation,
                    difficulty=difficulty,
                    source_chunk_ids=chunk_ids,
                    source=source_ref,
                )
            )

        return QuizResponse(
            session_id=session_id,
            questions=questions,
            metadata=QuizMetadata(
                total_chunks_searched=total_chunks_searched,
                retrieval_method="hybrid_rrf_mmr",
                model_used=self._model,
            ),
        )

    # ── Prompt Construction ──────────────────────────────────────────────

    @staticmethod
    def _build_prompt(
        chunks: list[RetrievedChunk],
        difficulty: Difficulty,
        num_questions: int,
        topic: Optional[str],
    ) -> str:
        """Assemble the generation prompt with context and instructions."""

        # Difficulty-specific instructions
        diff_instructions = {
            Difficulty.EASY: (
                "Generate EASY questions. Focus on basic recall, definitions, "
                "and straightforward facts directly stated in the context. "
                "Options should be clearly distinguishable."
            ),
            Difficulty.MEDIUM: (
                "Generate MEDIUM questions. Focus on application, comparison, "
                "and understanding of concepts. Require the student to connect "
                "ideas from the context. Include plausible distractors."
            ),
            Difficulty.HARD: (
                "Generate HARD questions. Focus on analysis, synthesis, "
                "edge-cases, and deeper reasoning. Questions should require "
                "inference beyond surface-level facts. Distractors should be "
                "very plausible and test nuanced understanding."
            ),
        }

        context_block = "\n\n---\n\n".join(
            f"[Chunk {i+1} | ID: {c.chunk_id}]\n{c.text}"
            for i, c in enumerate(chunks)
        )

        topic_line = f"\nTopic focus: {topic}\n" if topic else ""

        return f"""You are an expert quiz generator for educational content.
Your task is to create a multiple-choice quiz based STRICTLY on the provided context.

RULES:
- Generate exactly {num_questions} questions.
- Each question MUST have exactly 4 options labeled A, B, C, D.
- Each question MUST have exactly one correct answer.
- Every question and answer MUST be grounded in the provided context.
- Do NOT invent facts not present in the context.
- Provide a clear, educational explanation for each correct answer.

DIFFICULTY:
{diff_instructions[difficulty]}
{topic_line}
CONTEXT:
{context_block}

Generate the quiz now."""

    # ── Response Parsing ─────────────────────────────────────────────────

    @staticmethod
    def _parse_response(response) -> _LLMQuizOutput:
        """Parse the Gemini response into our internal model."""
        # Try structured parsing first (response.parsed)
        if hasattr(response, "parsed") and response.parsed is not None:
            return response.parsed

        # Fallback: parse the text content as JSON
        text = response.text
        if not text:
            raise ValueError("Empty response from Gemini")

        data = json.loads(text)
        return _LLMQuizOutput.model_validate(data)

    # ── Q&A: Answer a Question ───────────────────────────────────────────

    async def answer_question(
        self,
        question: str,
        context_chunks: list[RetrievedChunk],
        session_id: str,
    ) -> AskResponse:
        """
        Answer a student's question using retrieved context chunks.

        Parameters
        ----------
        question : str
            The student's free-form question.
        context_chunks : list[RetrievedChunk]
            Retrieved chunks providing the knowledge base.
        session_id : str
            Session identifier.

        Returns
        -------
        AskResponse
        """
        prompt = self._build_qa_prompt(question, context_chunks)

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_LLMAnswerOutput,
                    temperature=0.3,
                ),
            )

            # Parse structured output — always validate to ensure correct type
            raw = response.parsed if hasattr(response, "parsed") and response.parsed is not None else None
            if raw is not None:
                if isinstance(raw, _LLMAnswerOutput):
                    llm_answer = raw
                else:
                    llm_answer = _LLMAnswerOutput.model_validate(
                        raw if isinstance(raw, dict) else raw.__dict__
                    )
            else:
                text = response.text
                if not text:
                    raise ValueError("Empty response from Gemini")
                data = json.loads(text)
                llm_answer = _LLMAnswerOutput.model_validate(data)

        except Exception as exc:
            logger.error("Gemini Q&A failed: %s", exc)
            raise RuntimeError(f"LLM Q&A failed: {exc}") from exc

        # Build source references with page numbers from chunk metadata
        chunk_map = {c.chunk_id: c for c in context_chunks}
        sources: list[SourceReference] = []
        for chunk_id in llm_answer.cited_chunk_ids:
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                continue
            raw_pages = chunk.metadata.get("page_numbers", "")
            # page_numbers is stored as a comma-separated string in ChromaDB
            if isinstance(raw_pages, str) and raw_pages:
                page_numbers = [int(p) for p in raw_pages.split(",") if p.strip()]
            elif isinstance(raw_pages, list):
                page_numbers = raw_pages
            else:
                page_numbers = []
            snippet = chunk.text[:200] + ("…" if len(chunk.text) > 200 else "")
            sources.append(
                SourceReference(
                    page_numbers=page_numbers,
                    chunk_id=chunk_id,
                    snippet=snippet,
                )
            )

        # If LLM didn't cite any, include all retrieved chunks as sources
        if not sources:
            for c in context_chunks:
                raw_pages = c.metadata.get("page_numbers", "")
                if isinstance(raw_pages, str) and raw_pages:
                    page_numbers = [int(p) for p in raw_pages.split(",") if p.strip()]
                elif isinstance(raw_pages, list):
                    page_numbers = raw_pages
                else:
                    page_numbers = []
                snippet = c.text[:200] + ("…" if len(c.text) > 200 else "")
                sources.append(
                    SourceReference(
                        page_numbers=page_numbers,
                        chunk_id=c.chunk_id,
                        snippet=snippet,
                    )
                )

        return AskResponse(
            session_id=session_id,
            question=question,
            answer=llm_answer.answer,
            sources=sources,
            model_used=self._model,
        )

    @staticmethod
    def _build_qa_prompt(
        question: str,
        chunks: list[RetrievedChunk],
    ) -> str:
        """Build the Q&A prompt with context and chunk IDs."""
        context_block = "\n\n---\n\n".join(
            f"[Chunk ID: {c.chunk_id} | Pages: {c.metadata.get('page_numbers', '?')}]\n{c.text}"
            for c in chunks
        )

        return f"""You are an expert educational assistant. Answer the student's question
based STRICTLY on the provided context from their study material.

RULES:
- Answer the question thoroughly and clearly.
- ONLY use information from the provided context. Do NOT invent facts.
- In your response, reference which chunk IDs you used (by their exact Chunk ID).
- If the context does not contain enough information to answer, say so clearly.
- Keep the answer educational, clear, and well-structured.

STUDENT'S QUESTION:
{question}

CONTEXT:
{context_block}

Answer the question now."""

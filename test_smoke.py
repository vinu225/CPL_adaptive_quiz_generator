"""Quick smoke test for chunker and adaptive engine."""

from app.services.chunker import chunk_text
from app.services.adaptive_engine import AdaptiveEngine
from app.schemas.quiz import PerformanceSubmission, Difficulty

# -- Test Chunker --
text = "The quick brown fox jumps over the lazy dog. " * 100
chunks = chunk_text(text, "test123", chunk_size=20, chunk_overlap=5)
print(f"[Chunker] Chunks created: {len(chunks)}")
print(f"[Chunker] First chunk ID: {chunks[0]['id']}")
print(f"[Chunker] First chunk tokens: {chunks[0]['metadata']['token_count']}")
print(f"[Chunker] Last chunk ID: {chunks[-1]['id']}")
assert len(chunks) > 0
assert chunks[0]["metadata"]["session_id"] == "test123"
print("[Chunker] PASSED\n")

# -- Test Adaptive Engine --
engine = AdaptiveEngine()
state = engine.get_or_create_state("sess_abc")
assert state.current_difficulty == Difficulty.MEDIUM
assert state.total_answered == 0

# Submit 4 correct answers -> should escalate
for i in range(4):
    engine.submit_performance(
        PerformanceSubmission(
            session_id="sess_abc",
            question_id=f"q_{i}",
            selected_answer="A",
            is_correct=True,
        ),
        question_difficulty=Difficulty.MEDIUM,
    )

state = engine.get_state("sess_abc")
print("[Adaptive] After 4 correct Medium answers:")
print(f"  Total answered: {state.total_answered}")
print(f"  Accuracy: {state.accuracy_by_difficulty}")
print(f"  Recommended: {state.recommended_difficulty.value}")
assert state.recommended_difficulty == Difficulty.HARD, (
    f"Expected Hard, got {state.recommended_difficulty}"
)
print("[Adaptive] Escalation PASSED\n")

# Submit 4 wrong Hard answers -> should de-escalate
for i in range(4, 8):
    engine.submit_performance(
        PerformanceSubmission(
            session_id="sess_abc",
            question_id=f"q_{i}",
            selected_answer="B",
            is_correct=False,
        ),
        question_difficulty=Difficulty.HARD,
    )

state = engine.get_state("sess_abc")
print("[Adaptive] After 4 wrong Hard answers:")
print(f"  Total answered: {state.total_answered}")
print(f"  Accuracy: {state.accuracy_by_difficulty}")
print(f"  Recommended: {state.recommended_difficulty.value}")
assert state.recommended_difficulty == Difficulty.MEDIUM, (
    f"Expected Medium, got {state.recommended_difficulty}"
)
print("[Adaptive] De-escalation PASSED\n")

print("=" * 50)
print("All smoke tests PASSED")

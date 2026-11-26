"""Module 1: AI-powered English reading passage generator using Cohere."""

from pydantic import BaseModel, Field

from backend.config import Settings
from backend.llm_client import generate_structured_response
from backend.schemas import LengthOption, PassageRequest, PassageResponse

LENGTH_GUIDELINES: dict[LengthOption, str] = {
    "Short": "90 to 120 words (1 short paragraph)",
    "Medium": "160 to 210 words (2 to 3 paragraphs)",
    "Long": "260 to 320 words (3 to 4 paragraphs)",
}

DIFFICULTY_GUIDELINES: dict[str, str] = {
    "Beginner": "short, clear sentences, familiar everyday grammar, and smooth rhythm for early learners",
    "Intermediate": "varied sentence structures, natural transitions, and conversational yet articulate phrasing",
    "Advanced": "complex clauses, nuanced ideas, rich transitions, and expressive cadence suitable for advanced speakers",
}


class _PassageLLMOutput(BaseModel):
    """Internal structured schema expected from Gemini."""

    title: str = Field(description="A concise, engaging title for the reading passage.")
    content: str = Field(
        description="The complete English reading passage formatted in clean prose paragraphs without markdown headings or bullet points."
    )


def _resolve_length_instruction(request: PassageRequest) -> str:
    """Return a clear target length instruction for the prompt."""
    if request.length == "Custom" and request.custom_word_count is not None:
        lower = max(25, request.custom_word_count - 10)
        upper = request.custom_word_count + 10
        return f"approximately {request.custom_word_count} words ({lower} to {upper} words)"
    return LENGTH_GUIDELINES[request.length]


def generate_passage(
    request: PassageRequest,
    settings: Settings | None = None,
) -> PassageResponse:
    """Generate a personalized English reading passage based on user preferences."""
    length_instruction = _resolve_length_instruction(request)
    difficulty_note = DIFFICULTY_GUIDELINES[request.difficulty]

    system_prompt = (
        "You are an expert English reading and pronunciation coach. "
        "Write natural, engaging English passages designed specifically to be read aloud by learners. "
        "Avoid markdown formatting, bullet lists, parenthetical stage directions, or special symbols that disrupt reading aloud."
    )

    user_prompt = (
        f"Create a unique English reading passage with the following specifications:\n"
        f"- Topic: {request.topic.strip()}\n"
        f"- Difficulty level: {request.difficulty} ({difficulty_note})\n"
        f"- Target length: {length_instruction}\n"
        f"- Vocabulary complexity: {request.vocabulary_complexity}\n\n"
        "Return a concise title and the complete reading passage content."
    )

    generated = generate_structured_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=_PassageLLMOutput,
        temperature=0.8,
        settings=settings,
    )

    title = generated.title.strip()
    content = generated.content.strip()
    word_count = len(content.split())

    return PassageResponse(
        title=title,
        content=content,
        word_count=word_count,
        difficulty=request.difficulty,
        topic=request.topic.strip(),
        length=request.length,
        vocabulary_complexity=request.vocabulary_complexity,
    )

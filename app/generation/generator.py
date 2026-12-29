"""
Grounded Generation Engine with Inline Citation Contracts (Phase 3: Task 3.3 & 3.4)

Enforces:
1. Strict fact-grounding on numbered citation blocks [1], [2], [3]
2. Mandatory inline claim-level citations
3. Calibrated abstention when evidence is insufficient
4. Structured serialization to Pydantic models
"""

import os
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from app.generation import llm
from app.generation.context import ReconstructedContext, CitationBlock

load_dotenv()


class GroundedAnswer(BaseModel):
    """Encapsulates the final LLM response with citation trace and audit metadata."""
    query: str
    answer: str
    cited_indices: List[int] = Field(default_factory=list)
    has_insufficient_context: bool = False
    context_blocks_used: List[CitationBlock] = Field(default_factory=list)
    model_name: str
    from_llm: bool = False  # False when the offline fallback copied a sentence
    token_usage: Dict[str, int] = Field(default_factory=dict)


SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant adhering to strict factual grounding.

RULES:
1. Answer the user query using ONLY the provided numbered context blocks [1], [2] ,[3]....
2. Every factual statemnent or numerical claim MUST be followed by its bracketed citation, e.g. [1] or [1][2].
3. Do NOT extrapolate, speculate, or introduce external knowledge not present in the context.
4. If the provided context does NOT contain enough information to answer the question faithfully, you MUST reply:
    "I do not have sufficient information in the provided context to answer this question."
    followed bby a breif description of what information is missing.
5. Write short plain sentences, each with its own citation. No headings, lists, bold text or introductory lines.
6. Never describe the context itself. If the question could refer to several documents, name each one and describe it in its own cited sentence.

"""

class GroundedGenerator:
    """
    Coordinates LLM generation with citation contract enforcement.
    Uses Gemini or OpenAI when a key is set (see llm.py), and an offline fallback otherwise.
    """

    def __init__(
        self,
        client: Optional[Any] = None,
        model_name: Optional[str] = None,
        relevance_threshold: Optional[float] = None,
    ):
        self.model_name = model_name or llm.model_name() or "offline"
        self.relevance_threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else float(os.getenv("RELEVANCE_THRESHOLD", 0.60))
        )

        self._client = client or llm.connect()

    
    @staticmethod
    def extract_citations(text: str) -> List[int]:
        """Extracts unique sorted citation indices like [1] , [2] from generated text."""
        matches = re.findall(r"\[(\d+)\]", text)
        indices = sorted(list({int(m) for m in matches}))
        return indices

    @staticmethod
    def check_abstention(text: str) -> bool:
        """Detects if the model abstained due to insufficient context."""
        abstention_phrases = [
            "insufficient information",
            "not have sufficient",
            "do not have sufficient",
            "not enough information",
            "cannot be answered",
            "not mentioned in the provided context",
            "does not contain information",
        ]
        lower_text = text.lower()
        return any(phrase in lower_text for phrase in abstention_phrases)

    def generate(
        self,
        query: str,
        context: ReconstructedContext,
    ) -> GroundedAnswer:

        """
        Generates a grounded, cited answer from reconstructed context blocks.
        
        Args:
            query: User's question.
            context: ReconstructedContext object containing formatted text and CitationBlocks.
        
        Returns:
            GroundedAnswer Pydantic model.
        """
        # If no context was retrieved at all, abstain immediately 
        if not context.blocks:
            return GroundedAnswer(
                query=query,
                answer="I do not have sufficient information in the provided context to answer this question.",
                cited_indices=[],
                has_insufficient_context=True,
                context_blocks_used=[],
                model_name=self.model_name,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
            

        user_prompt = f"CONTEXT:\n{context.formatted_prompt_text}\n\nUSER QUESTION:\n{query}"
        from_llm, model_name = False, self.model_name
        # 1. Ask the language model if a key is configured
        if self._client:
            try:
                response = llm.ask(self._client, [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ])
                answer_text = response.choices[0].message.content.strip()
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                from_llm = True
                model_name = getattr(response, "model", None) or self.model_name

            except Exception as e:
                print(f"[GroundedGenerator] Language model call failed: {e}. Copying a sentence from the text instead.")
                answer_text = self._deterministic_fallback(query, context)
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        else:
            # Deterministic grounded synthesizer (for local testing/offline validation)
            answer_text = self._deterministic_fallback(query, context)
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        # 2. Extract citations and check abstention 
        cited_indices = self.extract_citations(answer_text)
        is_abstaining = self.check_abstention(answer_text)

        # 3. Resolve citation block used
        block_map = {b.citation_id: b for b in context.blocks}
        used_blocks = [block_map[idx] for idx in cited_indices if idx in block_map]

        return GroundedAnswer(
            query=query,
            answer=answer_text,
            cited_indices=cited_indices,
            has_insufficient_context=is_abstaining,
            context_blocks_used=used_blocks,
            model_name=model_name,
            from_llm=from_llm,
            token_usage=usage,
        )

    def _deterministic_fallback(self, query: str, context: ReconstructedContext) -> str:
        """
        Deterministic, offline answer synthesizer for testing without API keys.
        Extracts key sentences from the top citation block and formats with strict citations.
        Abstains if the cross-encoder score does not meet the relevance threshold.
        """
        top_block = context.blocks[0]

        # 1. Check cross-encoder relevance score threshold
        if top_block.highest_score < self.relevance_threshold:
            return "I do not have sufficient information in the provided context to answer this question. The retrieved documents do not meet the minimum relevance threshold."

        # 2. Extract single clean lines/sentences
        candidates = []
        for line in top_block.parent_text.splitlines():
            line = line.strip()
            if not line:
                continue
            for s in re.split(r"(?<=[.!?])\s+", line):
                s = s.strip()
                if len(s) > 10:
                    candidates.append(s)

        if not candidates:
            return "I do not have sufficient information in the provided context to answer this question."

        stopwords = {"what", "is", "the", "and", "how", "of", "in", "to", "a", "for", "was", "were", "who", "when", "did", "does", "are"}
        query_words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2 and w not in stopwords]

        best_sentence = candidates[0]
        max_matches = -1
        for s in candidates:
            s_lower = s.lower()
            matches = sum(1 for w in query_words if w in s_lower)
            if matches > max_matches:
                max_matches = matches
                best_sentence = s

        clean_s = best_sentence.strip("- *").rstrip(".")
        return f"{clean_s} [{top_block.citation_id}]."
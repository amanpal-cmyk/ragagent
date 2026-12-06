"""In-memory sliding-window conversation history manager."""

from typing import List, Tuple

from core.config import MAX_HISTORY_TURNS


class ConversationMemory:
    """Stores recent (human, assistant) turns capped at a configurable window."""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS) -> None:
        self.max_turns = max_turns
        self.history: List[Tuple[str, str]] = []

    def add_turn(self, human_message: str, ai_message: str) -> None:
        """Append a completed conversation turn and trim older turns."""
        self.history.append((human_message, ai_message))
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns :]

    def get_history(self) -> List[Tuple[str, str]]:
        """Return stored conversation turns."""
        return list(self.history)

    def clear(self) -> None:
        """Reset conversation history."""
        self.history = []
        print("[Memory] Conversation history cleared.")

    def __len__(self) -> int:
        return len(self.history)

    def __repr__(self) -> str:
        return f"ConversationMemory({len(self.history)} turns)"

import time
from collections import defaultdict
from dataclasses import dataclass, field
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from app.config import settings

SYSTEM_PROMPT = (
    "You are a helpful, concise, and accurate assistant. "
    "Use the session conversation history to maintain context across turns."
)


@dataclass
class ConversationStore:
    max_turns: int = settings.max_session_turns
    _history: dict[str, list[BaseMessage]] = field(default_factory=lambda: defaultdict(list))

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        return self._history[session_id][-(self.max_turns * 2) :]

    def add_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        msgs = self._history[session_id]
        msgs.append(HumanMessage(content=user_message))
        msgs.append(AIMessage(content=assistant_message))
        if len(msgs) > self.max_turns * 2:
            self._history[session_id] = msgs[-(self.max_turns * 2) :]

    def turn_count(self, session_id: str) -> int:
        return len(self.get_messages(session_id)) // 2

    def clear_session(self, session_id: str) -> None:
        self._history.pop(session_id, None)


class ChatService:
    def __init__(self) -> None:
        self.store = ConversationStore()
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{message}"),
            ]
        )
        self._llm: ChatOpenAI | None = None

    def _get_llm(self) -> ChatOpenAI:
        if self._llm is None:
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is missing in environment or .env")
            self._llm = ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                temperature=0.2,
            )
        return self._llm

    async def send_message(self, session_id: str, message: str) -> dict:
        history = self.store.get_messages(session_id)
        messages = self.prompt.format_messages(history=history, message=message)

        start = time.perf_counter()
        llm = self._get_llm()
        ai_msg = await llm.ainvoke(messages)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        reply_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        self.store.add_turn(session_id, message, reply_text)

        return {
            "session_id": session_id,
            "reply": reply_text,
            "model": settings.openai_model,
            "turns": self.store.turn_count(session_id),
            "latency_ms": latency_ms,
        }
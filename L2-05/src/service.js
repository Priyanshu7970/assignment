import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { ChatOpenAI } from "@langchain/openai";
import { settings } from "./config.js";

const SYSTEM_PROMPT =
  "You are a clear, concise, and helpful assistant. " +
  "Use prior turns in the session to stay consistent.";

export class StreamingChatService {
  constructor() {
    this.sessions = new Map();
    this.prompt = ChatPromptTemplate.fromMessages([
      ["system", SYSTEM_PROMPT],
      new MessagesPlaceholder("history"),
      ["human", "{message}"],
    ]);
  }

  createLlm(streaming = false) {
    if (!settings.openaiApiKey) {
      throw new Error("OPENAI_API_KEY is missing in environment or .env");
    }
    return new ChatOpenAI({
      model: settings.openaiModel,
      apiKey: settings.openaiApiKey,
      temperature: 0.2,
      streaming,
    });
  }

  getMessages(sessionId) {
    const msgs = this.sessions.get(sessionId) || [];
    return msgs.slice(-(settings.maxSessionTurns * 2));
  }

  addTurn(sessionId, userMessage, assistantMessage) {
    const msgs = this.sessions.get(sessionId) || [];
    msgs.push(new HumanMessage(userMessage), new AIMessage(assistantMessage));
    const maxItems = settings.maxSessionTurns * 2;
    this.sessions.set(sessionId, msgs.length > maxItems ? msgs.slice(-maxItems) : msgs);
  }

  clearSession(sessionId) {
    this.sessions.delete(sessionId);
  }

  async completeMessage(sessionId, message) {
    const formatted = await this.prompt.formatMessages({
      history: this.getMessages(sessionId),
      message,
    });
    const start = performance.now();
    const res = await this.createLlm(false).invoke(formatted);
    const latencyMs = Number((performance.now() - start).toFixed(2));
    const reply =
      typeof res.content === "string"
        ? res.content
        : JSON.stringify(res.content);
    this.addTurn(sessionId, message, reply);

    return {
      session_id: sessionId,
      reply,
      model: settings.openaiModel,
      turns: Math.floor(this.getMessages(sessionId).length / 2),
      latency_ms: latencyMs,
    };
  }

  async *streamMessage(sessionId, message) {
    const formatted = await this.prompt.formatMessages({
      history: this.getMessages(sessionId),
      message,
    });
    const llm = this.createLlm(true);
    const start = performance.now();
    const chunks = [];

    const stream = await llm.stream(formatted);
    for await (const chunk of stream) {
      const token = typeof chunk.content === "string" ? chunk.content : "";
      if (token) {
        chunks.push(token);
        yield { type: "token", token };
      }
    }

    const fullReply = chunks.join("");
    this.addTurn(sessionId, message, fullReply);
    yield {
      type: "done",
      session_id: sessionId,
      model: settings.openaiModel,
      turns: Math.floor(this.getMessages(sessionId).length / 2),
      latency_ms: Number((performance.now() - start).toFixed(2)),
    };
  }
}
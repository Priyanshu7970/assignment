import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { ChatOpenAI } from "@langchain/openai";
import { settings } from "./config.js";

const SYSTEM_PROMPT =
  "You are a helpful, concise, and accurate assistant. " +
  "Use the session conversation history to maintain context across turns.";

export class ChatService {
  constructor() {
    this.sessions = new Map();
    this.prompt = ChatPromptTemplate.fromMessages([
      ["system", SYSTEM_PROMPT],
      new MessagesPlaceholder("history"),
      ["human", "{message}"],
    ]);
    this.llm = null;
  }

  getLlm() {
    if (!settings.openaiApiKey) {
      throw new Error("OPENAI_API_KEY is missing in environment or .env");
    }
    if (!this.llm) {
      this.llm = new ChatOpenAI({
        model: settings.openaiModel,
        apiKey: settings.openaiApiKey,
        temperature: 0.2,
      });
    }
    return this.llm;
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

  async sendMessage(sessionId, message) {
    const history = this.getMessages(sessionId);
    const formatted = await this.prompt.formatMessages({ history, message });

    const start = performance.now();
    const response = await this.getLlm().invoke(formatted);
    const latencyMs = Number((performance.now() - start).toFixed(2));

    const reply = typeof response.content === "string" ? response.content : JSON.stringify(response.content);
    this.addTurn(sessionId, message, reply);

    return {
      session_id: sessionId,
      reply,
      model: settings.openaiModel,
      turns: Math.floor(this.getMessages(sessionId).length / 2),
      latency_ms: latencyMs,
    };
  }
}
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { z } from "zod";
import { settings } from "./config.js";

const SYSTEM_PROMPT =
  "You are a tool-enabled AI assistant. Use your available tools whenever the user asks " +
  "for exact arithmetic, current UTC/IST time, or current session statistics.";

export class AgentToolChatService {
  constructor() {
    this.sessions = new Map();
    this.prompt = ChatPromptTemplate.fromMessages([
      ["system", SYSTEM_PROMPT],
      new MessagesPlaceholder("history"),
      ["human", "{message}"],
    ]);
  }

  buildTools(sessionId) {
    const calculatorTool = tool(
      async ({ expression }) => {
        if (!/^[0-9+\-*/().\s%]+$/.test(expression)) {
          return "Invalid math expression.";
        }
        try {
          const val = Function(`"use strict"; return (${expression});`)();
          return String(val);
        } catch {
          return "Could not evaluate expression.";
        }
      },
      {
        name: "calculator",
        description: "Safely evaluate basic arithmetic expressions like (125 * 8) / 4.",
        schema: z.object({
          expression: z.string().describe("Arithmetic expression using numbers and + - * / ( )"),
        }),
      }
    );

    const timeTool = tool(
      async () =>
        JSON.stringify({
          utc: new Date().toISOString(),
          ist: new Date().toLocaleString("en-IN", { timeZone: "Asia/Kolkata" }),
        }),
      {
        name: "get_current_time",
        description: "Get the current date and time in UTC and IST.",
        schema: z.object({}),
      }
    );

    const sessionStatsTool = tool(
      async () => {
        const turns = Math.floor(this.getMessages(sessionId).length / 2);
        return JSON.stringify({
          session_id: sessionId,
          completed_turns: turns,
          max_turns: settings.maxSessionTurns,
        });
      },
      {
        name: "get_session_stats",
        description: "Return the active session ID and number of completed turns.",
        schema: z.object({}),
      }
    );

    return [calculatorTool, timeTool, sessionStatsTool];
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
    if (!settings.openaiApiKey) {
      throw new Error("OPENAI_API_KEY is missing in environment or .env");
    }

    const start = performance.now();
    const tools = this.buildTools(sessionId);
    const toolMap = Object.fromEntries(tools.map((t) => [t.name, t]));

    const llm = new ChatOpenAI({
      model: settings.openaiModel,
      apiKey: settings.openaiApiKey,
      temperature: 0.1,
    }).bindTools(tools);

    const messages = await this.prompt.formatMessages({
      history: this.getMessages(sessionId),
      message,
    });

    const toolsUsed = [];
    let aiResponse = await llm.invoke(messages);

    for (let step = 0; step < 4 && aiResponse.tool_calls?.length; step++) {
      messages.push(aiResponse);
      for (const call of aiResponse.tool_calls) {
        toolsUsed.push(call.name);
        const fn = toolMap[call.name];
        const output = fn ? await fn.invoke(call.args) : `Unknown tool: ${call.name}`;
        messages.push(new ToolMessage({ tool_call_id: call.id, content: String(output) }));
      }
      aiResponse = await llm.invoke(messages);
    }

    const reply =
      typeof aiResponse.content === "string"
        ? aiResponse.content
        : JSON.stringify(aiResponse.content);
    this.addTurn(sessionId, message, reply);

    return {
      session_id: sessionId,
      reply,
      tools_used: toolsUsed,
      model: settings.openaiModel,
      turns: Math.floor(this.getMessages(sessionId).length / 2),
      latency_ms: Number((performance.now() - start).toFixed(2)),
    };
  }
}

import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import { z } from "zod";
import { settings } from "./config.js";
import { AgentToolChatService } from "./service.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const chatService = new AgentToolChatService();

app.use(express.json());
app.use(express.static(path.join(__dirname, "../public")));

const ChatRequestSchema = z.object({
  session_id: z.string().trim().min(1).max(128),
  message: z.string().trim().min(1).max(4000),
});

app.get("/health", (_req, res) => {
  res.json({
    status: "healthy",
    env: settings.appEnv,
    llm_configured: Boolean(settings.openaiApiKey),
    tools: ["calculator", "get_current_time", "get_session_stats"],
  });
});

app.post("/chat", async (req, res) => {
  const parsed = ChatRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(422).json({
      status: "error",
      error: "Invalid request payload",
      detail: parsed.error.issues,
    });
  }
  try {
    const result = await chatService.sendMessage(parsed.data.session_id, parsed.data.message);
    return res.json({ status: "ok", ...result });
  } catch (err) {
    const statusCode = err.message.includes("OPENAI_API_KEY") ? 503 : 502;
    return res.status(statusCode).json({ status: "error", error: err.message });
  }
});

app.delete("/chat/:sessionId", (req, res) => {
  chatService.clearSession(req.params.sessionId);
  res.json({ status: "ok", session_id: req.params.sessionId, cleared: true });
});

app.listen(settings.port, () => {
  console.log(`L3-07 running at http://localhost:${settings.port}`);
});
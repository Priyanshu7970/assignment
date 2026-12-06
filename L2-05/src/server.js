import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import { z } from "zod";
import { settings } from "./config.js";
import { StreamingChatService } from "./service.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const chatService = new StreamingChatService();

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
    const result = await chatService.completeMessage(parsed.data.session_id, parsed.data.message);
    return res.json({ status: "ok", ...result });
  } catch (err) {
    const statusCode = err.message.includes("OPENAI_API_KEY") ? 503 : 502;
    return res.status(statusCode).json({ status: "error", error: err.message });
  }
});

app.post("/chat/stream", async (req, res) => {
  const parsed = ChatRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(422).json({
      status: "error",
      error: "Invalid request payload",
      detail: parsed.error.issues,
    });
  }

  try {
    chatService.createLlm(true);
  } catch (err) {
    return res.status(503).json({ status: "error", error: err.message });
  }

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");

  try {
    for await (const event of chatService.streamMessage(parsed.data.session_id, parsed.data.message)) {
      res.write(`data: ${JSON.stringify(event)}\n\n`);
    }
  } catch (err) {
    res.write(`data: ${JSON.stringify({ type: "error", error: err.message })}\n\n`);
  } finally {
    res.end();
  }
});

app.delete("/chat/:sessionId", (req, res) => {
  chatService.clearSession(req.params.sessionId);
  res.json({ status: "ok", session_id: req.params.sessionId, cleared: true });
});

app.listen(settings.port, () => {
  console.log(`L2-05 running at http://localhost:${settings.port}`);
});
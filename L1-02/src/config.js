import "dotenv/config";

export const settings = {
  port: Number(process.env.PORT || 8000),
  appEnv: process.env.APP_ENV || "development",
  openaiApiKey: process.env.OPENAI_API_KEY || "",
  openaiModel: process.env.OPENAI_MODEL || "gpt-4o-mini",
  maxSessionTurns: Number(process.env.MAX_SESSION_TURNS || 15),
};
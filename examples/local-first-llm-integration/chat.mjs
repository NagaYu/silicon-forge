// The entire integration surface between silicon-forge and any
// OpenAI-compatible client, demonstrated with zero dependencies.
// Run `silicon-forge serve smollm2:135m` first, then: node chat.mjs

const BASE_URL = process.env.SILICON_FORGE_URL ?? "http://127.0.0.1:11435/v1";

const models = await (await fetch(`${BASE_URL}/models`)).json();
console.log("served model:", models.data[0].id);

const resp = await fetch(`${BASE_URL}/chat/completions`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: models.data[0].id,
    messages: [{ role: "user", content: "In one sentence: why run LLMs on-device?" }],
    max_tokens: 60,
  }),
});
const completion = await resp.json();
console.log(completion.choices[0].message.content);
console.log("usage:", completion.usage);

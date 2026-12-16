# Jetson Nano: Qwen3.5-2B

The Nano uses CUDA 10.2 on SM53. This build makes the fork's Qwen3.5 support compile with CUDA 10.2, Tegra ARM NEON and GCC 8. Flash Attention is unavailable on this GPU, so the server uses standard attention.

Start the server (model file at `~/models/Qwen3.5-2B-UD-Q4_K_XL.gguf`):

```sh
./build-qwen35/bin/llama-server \
  -m ~/models/Qwen3.5-2B-UD-Q4_K_XL.gguf \
  -c 2048 -ngl 99 -t 4 \
  --host 0.0.0.0 --port 8080
```

Use `/completion` as a decision endpoint. Set temperature to `0` and request a fixed JSON shape:

```sh
curl http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Given the policy and request, decide approve or reject. Return JSON only with keys decision and reason. Policy: ... Request: ...", "temperature":0, "n_predict":80, "stream":false}'
```


*Examples:*


```sh
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Route the customer request.\nOptions:\n- refund: customer wants money back or return\n- technical_support: product is broken or not working\n- shipping_status: asking where the package is\n- needs_review: unclear or other requests\nReply in JSON with the chosen option."},
      {"role": "user", "content": "My headphones won'\''t turn on even after charging them all night."}
    ],
    "temperature": 0,
    "max_tokens": 32,
    "chat_template_kwargs": {"enable_thinking": false},
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "decision",
        "schema": {
          "type": "object",
          "properties": {
            "decision": {"type": "string", "enum": ["refund", "technical_support", "shipping_status", "needs_review"]}
          },
          "required": ["decision"],
          "additionalProperties": false
        }
      }
    }
  }'
```


```sh
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Pick the best action for the user input."},
      {"role": "user", "content": "Turn off the living room lights"}
    ],
    "temperature": 0,
    "max_tokens": 20,
    "chat_template_kwargs": {"enable_thinking": false},
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "schema": {
          "type": "object",
          "properties": {
            "decision": {"type": "string", "enum": ["smart_home", "web_search", "chat"]}
          },
          "required": ["decision"]
        }
      }
    }
  }'
```


```sh
curl -s http://<jetson-address>:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Route the user request.\nOptions:\nA) smart_home: control home devices\nB) web_search: needs fresh information\nC) chat: conversation or general help\nAnswer with the letter of one option."},
      {"role": "user", "content": "Turn off the living room lights"}
    ],
    "temperature": 0,
    "max_tokens": 1,
    "grammar": "root ::= \"A\" | \"B\" | \"C\"",
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```


The model was verified on the Nano with a successful load and completion request.

#!/usr/bin/env bash
# Fair A/B: FerrousLLM vs llama.cpp on the same GGUF, same quant, ctx, threads, greedy.
# Usage: ab_bench.sh <model.gguf> <prompt> <max_tokens> <ctx> <threads>
set -u
MODEL="${1:-/home/a/qwen06.gguf}"
PROMPT="${2:-The capital of France is a city in Europe and}"
MT="${3:-256}"
CTX="${4:-512}"
THREADS="${5:-8}"
LLAMA_PORT=8129
LLAMA_BIN="/home/a/apps/llama.cpp/build/bin/llama-server"
FERROUS="/home/a/ferrous-llm/target/release/ferrous-llm"

echo "=============================================="
echo " Model: $MODEL"
echo " tokens=$MT ctx=$CTX threads=$THREADS greedy(temp 0)"
echo "=============================================="

# ---- FerrousLLM ----
echo ""
echo "### FerrousLLM ###"
"$FERROUS" bench --model "$MODEL" --prompt "$PROMPT" \
  --max-tokens "$MT" --ctx "$CTX" --threads "$THREADS" --runs 3 2>&1 \
  | grep -iE "bench run|Summary" 

# ---- llama.cpp ----
echo ""
echo "### llama.cpp ###"
"$LLAMA_BIN" -m "$MODEL" --ctx-size "$CTX" -ngl 99 -t "$THREADS" --port "$LLAMA_PORT" \
  >/tmp/opencode/llama_ab.log 2>&1 &
LPID=$!
# wait for load
for i in $(seq 1 120); do
  grep -qi "model loaded" /tmp/opencode/llama_ab.log && break
  sleep 1
done
# warm-up request (discard)
curl -s -m 300 http://localhost:$LLAMA_PORT/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"max_tokens\":8,\"temperature\":0}" >/dev/null 2>&1
# timed run
curl -s -m 600 http://localhost:$LLAMA_PORT/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MT,\"temperature\":0}" \
  -o /tmp/opencode/llama_ab.json 2>/dev/null
python3 - <<'PY'
import json
try:
    d=json.load(open("/tmp/opencode/llama_ab.json"))
    t=d.get("timings",{})
    print(f"llama.cpp prompt_eval: {t.get('prompt_per_second',0):.1f} T/s  decode: {t.get('predicted_per_second',0):.1f} T/s  ({t.get('predicted_n',0)} tok in {t.get('predicted_ms',0)/1000:.2f}s)")
except Exception as e:
    print("llama.cpp parse error:", e)
PY
kill $LPID 2>/dev/null
wait $LPID 2>/dev/null
echo ""
echo "Done."
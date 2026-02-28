import ollama
import json
import re

# =============================
# SYSTEM PROMPT
# =============================

SYSTEM_PROMPT = """
You are a structured AI agent.

You must respond ONLY in valid JSON.

Valid formats:

Tool call:
{"action":"tool","tool_name":"calculator","input":"23+4"}

Final answer:
{"action":"final","answer":"The result is 27"}

Available tools:

1. calculator
   - Use for ANY arithmetic expression.
   - Examples: "23+4", "2026-1988", "10 * 5"

2. search
   - Use only for factual knowledge queries.

Rules:
- Arithmetic MUST use calculator.
- Never use search for math.
- After receiving a tool result, you MUST respond with final.
- Do NOT repeat the same tool call.
"""

# =============================
# TOOLS
# =============================

def calculator_tool(expression):
    try:
        return str(eval(expression))
    except:
        return "Invalid expression"

def search_tool(query):
    return f"No data found for '{query}'"

tools = {
    "calculator": calculator_tool,
    "search": search_tool
}

# =============================
# OPTIONAL DETERMINISTIC GUARD
# =============================

def is_strict_math(expr):
    return bool(re.fullmatch(r"[0-9\.\s\+\-\*\/\(\)]+", expr.strip()))

# =============================
# AGENT LOOP
# =============================

def run_agent(user_input, max_steps=5):

    # deterministic shortcut (prevents LLM confusion)
    if is_strict_math(user_input):
        return str(eval(user_input))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ]

    previous_calls = set()

    for step in range(max_steps):

        response = ollama.chat(
            model="gemma3:4b",
            messages=messages,
            options={"temperature": 0}
        )

        agent_reply = response["message"]["content"].strip()
        print(f"\nStep {step+1} Raw Output:\n{agent_reply}")

        match = re.search(r'\{.*?\}', agent_reply, re.DOTALL)
        if not match:
            return "Agent failed to produce JSON."

        try:
            agent_json = json.loads(match.group())
        except:
            return "Invalid JSON from agent."

        # FINAL
        if agent_json.get("action") == "final":
            return agent_json.get("answer")

        # TOOL CALL
        if agent_json.get("action") == "tool":

            tool_name = agent_json.get("tool_name")
            tool_input = agent_json.get("input")

            if tool_name not in tools:
                return "Invalid tool requested."

            signature = (tool_name, tool_input)

            if signature in previous_calls:
                return "Agent stuck repeating same tool call."

            previous_calls.add(signature)

            tool_result = tools[tool_name](tool_input)
            print("Tool Result:", tool_result)

            # Append assistant request
            messages.append({
                "role": "assistant",
                "content": agent_reply
            })

            # Append tool result
            messages.append({
                "role": "tool",
                "content": tool_result
            })

            continue

        return "Unknown action."

    return "Max steps reached."


# =============================
# CLI LOOP
# =============================

if __name__ == "__main__":

    print("Agentic AI CLI (type 'exit' to stop)\n")

    while True:
        user_input = input("Enter your query: ")

        if user_input.lower() == "exit":
            break

        result = run_agent(user_input)
        print("\nFinal Result:", result)
        print("-" * 50)
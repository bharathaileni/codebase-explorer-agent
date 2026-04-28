"""
graph.py — LangGraph Agent
============================
ReAct-style agent that reasons about user questions and uses tools
to explore the codebase. Supports multi-turn conversation with memory.

Architecture:
  User Question → Agent (LLM) → Decides which tool to call → 
  Executes tool → Reads result → Decides next action → ... → Final Answer
"""

import json
import re
from agent.llm import call_llm, get_current_provider
from agent.tools import (
    semantic_search, read_file, list_files, grep_code,
    TOOL_DESCRIPTIONS,
)


# System prompt for the ReAct agent
SYSTEM_PROMPT = """You are an expert code analyst agent. You help users understand codebases by exploring them using your tools.

## Your Tools

1. **semantic_search(query, n_results)** - Search code by meaning. Use natural language to find relevant code.
2. **read_file(filepath, start_line, end_line)** - Read a specific file's contents.
3. **list_files(directory)** - See the directory structure.
4. **grep_code(pattern, file_extension)** - Search for exact text/regex patterns.

## How to Work

- Think step by step about what information you need.
- Use tools to gather evidence before answering.
- Always cite specific files and line numbers in your answers.
- If your first search doesn't find what you need, try different queries or tools.
- Provide clear, well-structured explanations.

## Response Format

When you want to use a tool, respond with EXACTLY this format:
```
THOUGHT: <your reasoning about what to do next>
ACTION: <tool_name>
ACTION_INPUT: <json object with parameters>
```

When you have enough information to answer, respond with:
```
THOUGHT: <your final reasoning>
FINAL_ANSWER: <your complete answer to the user's question>
```

IMPORTANT: Use ONLY ONE action per response. Wait for the result before deciding the next step.
"""


def _parse_agent_response(response: str) -> dict:
    """
    Parse the agent's response to extract thought, action, and final answer.
    
    Returns a dict with keys:
      - thought: str
      - action: str (tool name) or None
      - action_input: dict or None  
      - final_answer: str or None
    """
    result = {"thought": "", "action": None, "action_input": None, "final_answer": None}

    # Extract THOUGHT
    thought_match = re.search(r"THOUGHT:\s*(.+?)(?=\n(?:ACTION|FINAL_ANSWER)|\Z)", response, re.DOTALL)
    if thought_match:
        result["thought"] = thought_match.group(1).strip()

    # Check for FINAL_ANSWER
    final_match = re.search(r"FINAL_ANSWER:\s*(.+)", response, re.DOTALL)
    if final_match:
        result["final_answer"] = final_match.group(1).strip()
        return result

    # Check for ACTION
    action_match = re.search(r"ACTION:\s*(\w+)", response)
    if action_match:
        result["action"] = action_match.group(1).strip()

    # Check for ACTION_INPUT
    input_match = re.search(r"ACTION_INPUT:\s*(\{.+?\})", response, re.DOTALL)
    if input_match:
        try:
            result["action_input"] = json.loads(input_match.group(1))
        except json.JSONDecodeError:
            # Try to fix common JSON issues
            raw = input_match.group(1)
            raw = raw.replace("'", '"')
            try:
                result["action_input"] = json.loads(raw)
            except json.JSONDecodeError:
                result["action_input"] = {"query": raw}

    return result


def _execute_tool(action: str, action_input: dict,
                   collection_name: str, repo_path: str) -> str:
    """Execute a tool and return the result as a string."""

    if action == "semantic_search":
        query = action_input.get("query", "")
        n_results = action_input.get("n_results", 8)
        return semantic_search(query, collection_name, n_results)

    elif action == "read_file":
        filepath = action_input.get("filepath", "")
        start_line = action_input.get("start_line")
        end_line = action_input.get("end_line")
        return read_file(filepath, repo_path, start_line, end_line)

    elif action == "list_files":
        directory = action_input.get("directory", "")
        return list_files(repo_path, directory)

    elif action == "grep_code":
        pattern = action_input.get("pattern", "")
        file_ext = action_input.get("file_extension")
        return grep_code(pattern, repo_path, file_ext)

    else:
        return f"Unknown tool: {action}. Available tools: semantic_search, read_file, list_files, grep_code"


def run_agent(question: str, collection_name: str, repo_path: str,
              conversation_history: list = None, max_steps: int = 8,
              on_step: callable = None) -> dict:
    """
    Run the ReAct agent to answer a question about the codebase.
    
    Args:
        question: User's question in plain English
        collection_name: ChromaDB collection name for this repo
        repo_path: Absolute path to the cloned repo
        conversation_history: Optional list of previous messages for context
        max_steps: Maximum number of tool-use steps (prevents infinite loops)
        on_step: Optional callback(step_info) for real-time UI updates
    
    Returns:
        Dict with:
          - answer: The final answer string
          - steps: List of (thought, action, observation) tuples
          - provider: Which LLM was used (gemini/groq)
    """
    steps = []
    
    # Build the full prompt with conversation context
    tool_desc = "\n".join([
        f"- {t['name']}: {t['description']}"
        for t in TOOL_DESCRIPTIONS.values()
    ])

    # Build conversation context
    context_parts = []
    if conversation_history:
        context_parts.append("Previous conversation:\n")
        for msg in conversation_history[-4:]:  # Last 4 messages for context
            role = msg["role"].upper()
            context_parts.append(f"{role}: {msg['content']}\n")
        context_parts.append("\n")

    context_str = "".join(context_parts)

    # Initial prompt
    current_prompt = (
        f"{context_str}"
        f"Repository: {repo_path}\n"
        f"Available tools:\n{tool_desc}\n\n"
        f"User Question: {question}\n\n"
        f"Think step by step. Use tools to find the answer. "
        f"Start with a THOUGHT about what you need to find."
    )

    scratchpad = ""  # Accumulates tool results for context

    for step_num in range(max_steps):
        # Call LLM
        full_prompt = current_prompt + scratchpad
        response = call_llm(full_prompt, system_prompt=SYSTEM_PROMPT)

        # Parse response
        parsed = _parse_agent_response(response)

        step_info = {
            "step": step_num + 1,
            "thought": parsed["thought"],
            "action": parsed["action"],
            "action_input": parsed["action_input"],
            "observation": None,
            "final_answer": parsed["final_answer"],
        }

        # If we have a final answer, we're done
        if parsed["final_answer"]:
            step_info["observation"] = "(completed)"
            steps.append(step_info)
            if on_step:
                on_step(step_info)
            return {
                "answer": parsed["final_answer"],
                "steps": steps,
                "provider": get_current_provider(),
            }

        # Execute the tool
        if parsed["action"] and parsed["action_input"]:
            observation = _execute_tool(
                parsed["action"], parsed["action_input"],
                collection_name, repo_path,
            )
            # Truncate long observations to stay within token limits
            if len(observation) > 1500:
                observation = observation[:1500] + "\n... (truncated)"
            step_info["observation"] = observation

            # Add to scratchpad for next iteration
            scratchpad += (
                f"\n\nStep {step_num + 1}:\n"
                f"THOUGHT: {parsed['thought']}\n"
                f"ACTION: {parsed['action']}\n"
                f"ACTION_INPUT: {json.dumps(parsed['action_input'])}\n"
                f"OBSERVATION: {observation}\n"
            )
        else:
            # Agent didn't use a tool properly — nudge it
            scratchpad += (
                f"\n\nStep {step_num + 1}:\n"
                f"OBSERVATION: Your response was not in the correct format. "
                f"Please use either ACTION/ACTION_INPUT to use a tool, "
                f"or FINAL_ANSWER to give your response.\n"
            )

        steps.append(step_info)
        if on_step:
            on_step(step_info)

    # If we hit max steps, force a final answer
    force_prompt = (
        full_prompt + scratchpad +
        "\n\nYou've used all your tool calls. Based on what you've found so far, "
        "provide your FINAL_ANSWER now."
    )
    response = call_llm(force_prompt, system_prompt=SYSTEM_PROMPT)
    parsed = _parse_agent_response(response)

    final_answer = parsed.get("final_answer") or response
    steps.append({
        "step": len(steps) + 1,
        "thought": "Forced final answer after max steps",
        "action": None,
        "action_input": None,
        "observation": "(completed)",
        "final_answer": final_answer,
    })

    return {
        "answer": final_answer,
        "steps": steps,
        "provider": get_current_provider(),
    }

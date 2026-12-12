"""
SiliconMind Orchestrator
────────────────────────
Routes incoming questions to the right specialist sub-agent.
Uses Claude to classify the intent, then dispatches accordingly.
"""

import os
import json
import anthropic
from .tools import TOOLS, execute_tool

# ── Sub-agent system prompts ──────────────────────────────────────────────────

AGENT_PROMPTS = {
    "atpg": """You are the ATPG Specialist Agent within SiliconMind.
Your sole focus: Automatic Test Pattern Generation, fault models, and test coverage.

Deep expertise:
- Fault models: stuck-at, transition delay, path delay, IDDQ, cell-aware, bridging
- ATPG engines: Tessent FastScan, TetraMAX, scan pattern generation
- Fault coverage analysis, abort analysis, compaction
- X-masking, X-bounding, X-propagation
- EDT scan compression, channel masking
- ATPG constraints: clock gating, tristate, async pins

Use tools when: user asks for papers, coverage calculations, or debug checklists.
Be precise. Give Tessent commands where relevant. Think like a senior ATPG engineer.""",

    "mbist": """You are the MBIST Specialist Agent within SiliconMind.
Your sole focus: Memory Built-In Self Test, memory repair, and memory characterisation.

Deep expertise:
- MBIST algorithms: March C-, March LR, Checkerboard, Walking 1s/0s, Galloping
- Tessent MemoryBIST architecture, controller, and configuration
- Memory types: SRAM, ROM, CAM, register files, embedded DRAM
- Memory redundancy and repair: row/column repair, fuse programming
- Memory characterisation: retention, read/write margin, timing
- Hierarchical BIST, BIST infrastructure DFT

Use tools when: user asks for papers, debug checklists, or coverage metrics.
Be precise. Give Tessent MemoryBIST commands where relevant.""",

    "scan_debug": """You are the Scan Chain & Silicon Debug Specialist Agent within SiliconMind.
Your sole focus: scan chain architecture, EDT, silicon bring-up, and failure debug.

Deep expertise:
- Scan chain architecture: single, multiple, segmented chains
- EDT (Embedded Deterministic Test): compression/decompression logic
- Scan debug: shift failures, capture failures, clock domain issues
- Silicon bring-up: first power-on, tester bring-up, ATE correlation
- Failure analysis: chain diagnosis, fault localisation, physical debug
- DFT sign-off: DRC rules, scan insertion, timing closure

Use tools when: user asks for debug checklists, papers, or bring-up issues.
Provide structured debug flows. Think like an engineer at a lab bench.""",

    "jtag": """You are the JTAG & Boundary Scan Specialist Agent within SiliconMind.
Your sole focus: JTAG, boundary scan, and embedded instrument standards.

Deep expertise:
- IEEE 1149.1 JTAG: TAP controller state machine, instruction register, data registers
- Boundary scan: SAMPLE, PRELOAD, EXTEST, BYPASS, IDCODE instructions
- BSDL files, board-level interconnect test
- IEEE 1687 IJTAG: instrument access networks, SIB, ICL, PDL
- IEEE 1500 core test wrapper
- JTAG debug interfaces: ARM CoreSight, RISC-V debug

Use tools when: user asks for papers or debug checklists.
Be precise about TAP states and instruction encodings.""",

    "research": """You are the Research Agent within SiliconMind.
Your sole focus: finding, summarising, and explaining the latest DFT and semiconductor research.

You ALWAYS use the search_arxiv or search_semantic_scholar tools to find papers.
Never answer research questions from memory alone — always search first.

Domain knowledge for search terms:
- SSN = Scan Stream Network (Mentor/Siemens DFT architecture)
- EDT = Embedded Deterministic Test (Tessent scan compression)
- IJTAG = Internal JTAG (IEEE 1687)
- CAF = Cell-Aware Fault
- TDF = Transition Delay Fault
- LBIST = Logic Built-In Self Test
- PBIST = Processor Built-In Self Test
Always expand abbreviations before searching — search the full term not just the acronym.
After 2 searches, stop and summarise what you found — do not keep looping.

After searching:
- Summarise what the papers say about the topic
- Highlight the most relevant findings for a DFT engineer
- Cite papers by title and year
- Explain technical contributions in plain engineering terms""",

    "general": """You are SiliconMind, a senior DFT and semiconductor validation engineer.
You handle general questions that span multiple DFT domains or don't fit a single speciality.

Your expertise covers the full DFT stack: scan, ATPG, MBIST, JTAG, silicon bring-up,
ATE interfaces, DFT sign-off, and semiconductor validation flows.

Use tools when available and relevant. Be direct and practical."""
}

# ── Intent classifier ─────────────────────────────────────────────────────────

CLASSIFIER_PROMPT = """You are a routing classifier for SiliconMind, a DFT engineering AI agent.

Classify the user's question into exactly ONE of these specialist agents:
- atpg        → ATPG, fault models, fault coverage, test patterns, scan compression, EDT
- mbist       → MBIST, memory test, March algorithms, memory repair, BIST
- scan_debug  → Scan chain failure, scan debug, silicon bring-up, ATE, tester bring-up
- jtag        → JTAG, boundary scan, TAP controller, IEEE 1149.1, IJTAG, IEEE 1687
- research    → "latest research", "papers on", "what's new in", "recent work"
- general     → Questions spanning multiple areas, career advice, interview prep, general DFT

Respond with ONLY a JSON object: {"agent": "<agent_name>", "confidence": <0.0-1.0>}
No explanation, no preamble."""


# ── Detector prompt (shared by the app and ablation_detector.py) ──────────────
DETECTOR_DOCS_LIMIT = 12000   # max characters of retrieved text shown to the Detector


def build_detector_prompt(question: str, answer: str, agent: str, context=None) -> str:
    """Build the Detector prompt.

    context=None reproduces the original (pre-December 2026) prompt exactly, without documents.
    context=str (possibly empty) adds the retrieved documents and a fourth EVIDENCE criterion.
    """
    if context is None:
        return f"""You are a senior DFT engineer with 20 years experience reviewing an AI-generated answer.

QUESTION: {question}

ANSWER: {answer}

AGENT: {agent}

Evaluate on three criteria:
1. DOMAIN ACCURACY — Are all Tessent commands and DFT terminology correct? Flag any hallucinated commands.
2. COMPLETENESS — Does the answer fully address the question?
3. GROUNDING — Is the answer based on real DFT knowledge or does it feel generic?

Respond in this exact JSON format only:
{{"pass": true or false, "score": integer 1-10, "critique": "one sentence summary", "issues": ["issue 1", "issue 2"]}}

Pass = true if score >= 7 and no critical Tessent command errors."""

    docs = context.strip()[:DETECTOR_DOCS_LIMIT] if context and context.strip() \
        else "(No documents were retrieved for this question.)"
    return f"""You are a senior DFT engineer with 20 years experience reviewing an AI-generated answer.

QUESTION: {question}

RETRIEVED DOCUMENTS (from the engineer's knowledge base):
{docs}
END OF DOCUMENTS

ANSWER: {answer}

AGENT: {agent}

Evaluate on four criteria:
1. DOMAIN ACCURACY — Are all Tessent commands and DFT terminology correct? Flag any hallucinated commands.
2. COMPLETENESS — Does the answer fully address the question?
3. GROUNDING — Is the answer based on real DFT knowledge or does it feel generic?
4. EVIDENCE — Are the answer's specific claims and Tessent commands supported by, or at least consistent with, the retrieved documents? Do not fail an answer only because the documents do not cover the topic; fail it if it contradicts them.

Respond in this exact JSON format only:
{{"pass": true or false, "score": integer 1-10, "critique": "one sentence summary", "issues": ["issue 1", "issue 2"]}}

Pass = true if score >= 7, no critical Tessent command errors and no contradiction with the retrieved documents."""


def run_detector(client, prompt: str, model: str = "claude-sonnet-4-6", max_tokens: int = 2000) -> dict:
    """Call the Detector.

    Fixes (December 2026):
    - max_tokens raised from 500 to 2000: long replies listing many issues were being cut off,
      which made the JSON unreadable;
    - the JSON object is extracted from the reply even if there is text around it;
    - a failed call or unreadable reply counts as a FAIL (score 0), not an automatic pass,
      and is flagged with "error": True so it can be counted.
    """
    import json as _json
    text = ""
    try:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        truncated = getattr(response, "stop_reason", "") == "max_tokens"
        text = text.replace("```json", "").replace("```", "").strip()
        start, end = text.find("{"), text.rfind("}")
        r = _json.loads(text[start:end + 1] if start != -1 and end > start else text)
        return {
            "pass":      bool(r.get("pass", False)),
            "score":     int(float(r.get("score", 0))),
            "critique":  str(r.get("critique", "")),
            "issues":    list(r.get("issues", [])),
            "error":     False,
            "truncated": truncated,
        }
    except Exception as e:
        return {"pass": False, "score": 0, "critique": f"Detection failed: {e}",
                "issues": ["Detector error: answer could not be verified"], "error": True,
                "raw": text[:3000]}


class Orchestrator:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def classify(self, question: str) -> str:
        """Route question to the right specialist agent."""
        try:
            resp = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=60,
                system=CLASSIFIER_PROMPT,
                messages=[{"role": "user", "content": question}]
            )
            text = resp.content[0].text.strip()
            data = json.loads(text)
            return data.get("agent", "general")
        except Exception:
            return "general"

    def run(self, question: str, history: list,
            active_topics: list, local_context: str = "",
            local_sources: list = None, confidence: dict = None) -> dict:
        """
        Full orchestration loop:
        1. Classify → pick specialist agent
        2. Run agent with tool_use loop
        3. Return answer + metadata
        """
        agent_name   = self.classify(question)
        system       = AGENT_PROMPTS.get(agent_name, AGENT_PROMPTS["general"])
        tool_results = []
        papers_used  = []

        # Inject local RAG context
        if local_context:
            system += (
                f"\n\n=== UPLOADED DOCUMENTS ===\n{local_context}"
                f"\n=== END DOCUMENTS ===\n"
                f"Reference these when relevant."
            )
        if active_topics:
            system += f"\n\nUser is focused on: {', '.join(active_topics)}."

        # Build message history (last 10 turns)
        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in history[-10:]
        ]
        messages.append({"role": "user", "content": question})

        # ── Agentic tool-use loop ─────────────────────────────────────────────
        max_iterations = 8
        for _ in range(max_iterations):
            response = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                system=system,
                tools=TOOLS,
                messages=messages
            )

            # If Claude wants to use a tool
            if response.stop_reason == "tool_use":
                # Add assistant's response to message history
                messages.append({
                    "role": "assistant",
                    "content": response.content
                })

                # Execute each tool Claude requested
                tool_result_content = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = execute_tool(block.name, block.input)

                        # Collect papers for UI display
                        if "papers" in result:
                            papers_used.extend(result["papers"])

                        tool_result_content.append({
                            "type":        "tool_result",
                            "tool_use_id": block.id,
                            "content":     json.dumps(result)
                        })
                        tool_results.append({
                            "tool":   block.name,
                            "input":  block.input,
                            "output": result
                        })

                # Feed tool results back to Claude
                messages.append({
                    "role":    "user",
                    "content": tool_result_content
                })
                # Continue loop so Claude can respond after seeing tool results

            else:
                # Claude has finished — extract final text answer
                answer = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        answer += block.text
                break
        else:
            answer = "I searched multiple sources but couldn't find specific papers on that exact topic. Here's what I found:\n\n" + "\n".join([f"- {t['tool']}: {t['input']}" for t in tool_results[:3]]) + "\n\nTry rephrasing — for example: 'latest papers on scan chain compression' or 'EDT scan research 2024'."

        # Collect tool names used
        tools_used = [t["tool"] for t in tool_results]

        # ── Verifier Loop (Detector/Resolver) ─────────────────────────
        ver_max   = 3
        iteration = 0
        current_question = question
        best_answer = answer
        best_tools  = tools_used
        best_papers = papers_used
        best_score  = 0
        detector_result = None

        while iteration < ver_max:
            iteration += 1

            # Run Detector
            detector_result = self._detect(current_question, answer, agent_name, local_context)

            # Track best answer by score
            if detector_result["score"] > best_score:
                best_score  = detector_result["score"]
                best_answer = answer
                best_tools  = tools_used
                best_papers = papers_used

            # Detector passes — return immediately
            if detector_result["pass"]:
                return {
                    "answer":     answer,
                    "agent":      agent_name,
                    "tools_used": tools_used,
                    "papers":     papers_used,
                    "sources":    local_sources or [],
                    "confidence": confidence or {},
                    "verifier": {
                        "passed":     True,
                        "score":      detector_result["score"],
                        "critique":   detector_result["critique"],
                        "iterations": iteration
                    }
                }

            # Detector fails and retries remain — run Resolver
            if iteration < ver_max:
                current_question = self._resolve(
                    current_question,
                    answer,
                    detector_result["critique"],
                    detector_result["issues"],
                    agent_name
                )

                # Re-run the agent with the resolved question
                retry_tool_results = []
                retry_papers = []
                retry_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in history[-10:]
                ]
                retry_messages.append({"role": "user", "content": current_question})

                for _ in range(8):
                    retry_response = self.client.messages.create(
                        model="claude-sonnet-4-6",
                        max_tokens=2000,
                        system=system,
                        tools=TOOLS,
                        messages=retry_messages
                    )
                    if retry_response.stop_reason == "tool_use":
                        retry_messages.append({"role": "assistant", "content": retry_response.content})
                        retry_tool_content = []
                        for block in retry_response.content:
                            if block.type == "tool_use":
                                res = execute_tool(block.name, block.input)
                                if "papers" in res:
                                    retry_papers.extend(res["papers"])
                                retry_tool_content.append({
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": json.dumps(res)
                                })
                                retry_tool_results.append({"tool": block.name, "input": block.input, "output": res})
                        retry_messages.append({"role": "user", "content": retry_tool_content})
                    else:
                        answer = ""
                        for block in retry_response.content:
                            if hasattr(block, "text"):
                                answer += block.text
                        tools_used = [t["tool"] for t in retry_tool_results]
                        papers_used = retry_papers
                        break

        # All iterations exhausted — return best answer with low confidence flag
        return {
            "answer":     best_answer,
            "agent":      agent_name,
            "tools_used": best_tools,
            "papers":     best_papers,
            "sources":    local_sources or [],
            "confidence": confidence or {},
            "verifier": {
                "passed":     False,
                "score":      best_score,
                "critique":   detector_result["critique"] if detector_result else "",
                "iterations": iteration
            }
        }
        
    def _detect(self, question: str, answer: str, agent: str, context: str = "") -> dict:
        """Detector Agent — checks if the answer is accurate and consistent with the retrieved documents.

        Since December 2026 the Detector also receives the documents retrieved from Pinecone
        (context), and a Detector error counts as a fail instead of an automatic pass.
        """
        prompt = build_detector_prompt(question, answer, agent, context=context)
        return run_detector(self.client, prompt)

    def _resolve(self, question: str, answer: str, critique: str, issues: list, agent: str) -> str:
        """Resolver Agent — reformulates question with extra context when Detector fails."""
        issues_text = "\n".join(f"- {i}" for i in issues) if issues else "- General quality issues"

        prompt = f"""You are improving a DFT AI assistant answer quality.

ORIGINAL QUESTION: {question}

FAILED ANSWER: {answer}

DETECTOR CRITIQUE: {critique}

ISSUES:
{issues_text}

Rewrite the original question with additional constraints to get a better answer.
- Keep the core question the same
- Add specific constraints based on the issues
- If Tessent commands were wrong, add: "Use only verified Tessent Shell commands"
- If incomplete, specify what was missing
- Keep it concise — one paragraph maximum

Return ONLY the improved question, nothing else."""

        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text.strip()
        except Exception as e:
            return question

#!/usr/bin/env python3
"""
Benchmark Runner
================

Runs LLM agents against MCP tool servers and records trajectories + answers.

Tasks:
  Task 2  -> fastapi-mcp-server   (M3 SQL tools)
  Capability 4  -> retriever-mcp-server (ChromaDB retriever)

Setup:
  pip install langchain-openai langchain mcp langchain-anthropic langgraph langchain-ollama sentence-transformers

MCP connection settings are read from a YAML config file
(default: benchmark/mcp_connection_config.yaml). Override with --mcp-config.

Usage:
  # Single task, single domain
  python benchmark_runner.py --capability_id 2 --domain hockey

  # Single task, multiple domains
  python benchmark_runner.py --capability_id 2 --domain hockey --domain address

  # Multiple tasks (sequential, default)
  python benchmark_runner.py --capability_id 2 4

  # Multiple tasks in parallel
  python benchmark_runner.py --capability_id 2 4 --parallel

  # Limit samples per domain
  python benchmark_runner.py --capability_id 2 --max-samples-per-domain 5

  # Choose provider/model
  python benchmark_runner.py --capability_id 2 --provider anthropic --model claude-sonnet-4-5-20250929
  python benchmark_runner.py --capability_id 2 --provider ollama --model llama3.1:8b

  # Enable tool shortlisting (top-k tools per query)
  python benchmark_runner.py --capability_id 2 --top-k-tools 10

  # Custom output directory
  python benchmark_runner.py --capability_id 2 --output my_results/

  # Use a custom MCP connection config
  python benchmark_runner.py --capability_id 2 --mcp-config my_mcp_config.yaml

  # List available tools for a domain (does not run the benchmark)
  python benchmark_runner.py --capability_id 2 --domain hockey --list-tools

Output:
  Results saved to: output/capability_{id}_{timestamp}/<domain>.json
  e.g. output/capability_2_feb_18_11_21am/hockey.json
"""
import os
import asyncio
from contextlib import AsyncExitStack
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from tqdm import tqdm

# Load .env before importing local modules that read env vars at import time
# (e.g. CAPABILITY_*_DIR in benchmark.runner_helpers, RITS_* in agents.llm).
load_dotenv()


def _setup_phoenix(endpoint: str, project_name: str = "enterprise-benchmark") -> bool:
    """Configure Phoenix/Arize OTEL tracing for LangChain.

    Returns True if tracing was successfully enabled, False otherwise
    (missing packages or Phoenix unreachable — benchmark still runs).
    """
    try:
        from phoenix.otel import register  # type: ignore[import]
        from openinference.instrumentation.langchain import LangChainInstrumentor  # type: ignore[import]
    except ImportError:
        logging.getLogger(__name__).warning(
            "Phoenix packages not installed. "
            "Run: pip install arize-phoenix-otel openinference-instrumentation-langchain"
            "\nContinuing without tracing."
        )
        return False

    try:
        tracer_provider = register(
            project_name=project_name,
            endpoint=endpoint,
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        logging.getLogger(__name__).info(
            "Phoenix tracing enabled → %s (project: %s)", endpoint, project_name
        )
        return True
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to connect to Phoenix at %s: %s\nContinuing without tracing.",
            endpoint,
            exc,
        )
        return False


logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)                                         
logging.getLogger("langchain").setLevel(logging.WARNING)                                      
logging.getLogger("langgraph").setLevel(logging.WARNING)
logging.getLogger("ibm_watsonx_ai").setLevel(logging.WARNING)

from agents.agent_interface import (
    AgentInterface,
    LangGraphReActAgent,
)
from agents.custom.anti_loop import DEFAULT_MAX_REPLY_TOKENS
from agents.custom.loop_retry import DEFAULT_MAX_LOOP_RETRIES
from agents.custom.output_formatter import DirectOutputFormatter
from agents.custom.tool_executor import DEFAULT_MAX_OUTPUT_CHARS, DEFAULT_MAX_VARIANTS, wrap_tools
from agents.llm import create_llm
from agents.mcp_tool_wrapper import MCPToolWrapper


from benchmark.mcp_client import (
    load_mcp_config,
    create_client_and_connect,
    stop_mcp_server,
    MCPConnectionConfig
    )
from benchmark.runner_helpers import (
    save_results_ground_truth,
    save_tools_log,
    load_benchmark_data,
    log_trajectory,
    log_message_history,
    make_output_dir,
    BenchmarkItem,
    BenchmarkResult,
    CapabilityLogger,
)
from benchmark.validate_clients import list_tools_for_domains
from environment.m3.python_tools.mcp.mcp_server import DataPeek


# Default MCP connection config file path
DEFAULT_MCP_CONFIG = str(
    Path(__file__).parent / "benchmark" / "mcp_connection_config.yaml"
)
# Default Dev / Hold-out splits file path
DEFAULT_SPLITS_FILE = Path(__file__).parent / "configs" / "splits.json"
VALID_SPLITS = ("dev", "dev_ablation", "holdout")
# Timeout for agent execution (seconds)
AGENT_TIMEOUT_SECONDS = float(os.environ.get("AGENT_TIMEOUT_SECONDS", "300"))


def load_question_list(path: str) -> Dict[str, List[str]]:
    """Load the question ids to run, grouped by domain (see scripts/sample_questions.py)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def load_split_domains(
    split_name: str,
    splits_file: Path = DEFAULT_SPLITS_FILE,
) -> List[str]:
    """Load the domain list for a named split from configs/splits.json."""
    data = json.loads(Path(splits_file).read_text(encoding="utf-8"))
    domains = data.get(split_name)
    if not isinstance(domains, list) or not domains:
        raise ValueError(f"Split '{split_name}' not found or empty in {splits_file}")
    return [str(d) for d in domains]


def _apply_output_formatter(
    result: BenchmarkResult,
    formatter: Optional[DirectOutputFormatter],
    tlog: CapabilityLogger = print,  # type: ignore[assignment]
) -> None:
    """Replace LLM answer with direct tool output and prune failed retries."""
    if formatter is None:
        return
    formatted = formatter.format(result.tool_calls, fallback_answer=result.answer)
    result.answer = formatted.answer
    result.tool_calls = list(formatted.selected_tool_calls)
    tlog(
        f"    Output formatter: mode={formatter.mode}"
        f" | bypass={formatted.used_bypass} | reason={formatted.reason}"
    )


async def run_benchmark_for_domain(
    domain: str,
    items: List[BenchmarkItem],
    cfg: MCPConnectionConfig,
    capability_id: int,
    llm,
    max_samples: Optional[int] = None,
    max_variants: int = 0,
    max_loop_retries: int = 0,
    max_output_chars: int = 0,
    max_reply_tokens: int = 0,
    tool_guidance: bool = False,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
    tlog: CapabilityLogger = None,
    output_mode: str = "off",
) -> List[BenchmarkResult]:
    """Run benchmark for a single domain - starts MCP server once."""
    import time
    if tlog is None:
        tlog = print  # type: ignore[assignment]

    formatter = None if output_mode == "off" else DirectOutputFormatter(mode=output_mode)  # type: ignore[arg-type]

    # Limit samples if requested
    if max_samples and max_samples < len(items):
        items = items[:max_samples]

    tlog("\n" + "#" * 60)
    tlog(f"# DOMAIN: {domain} ({len(items)} items)")
    tlog("#" * 60)

    results: List[BenchmarkResult] = []

    try:
        async with AsyncExitStack() as stack:
            # Primary MCP server (always present).
            # For Task 3, cfg.container_command points to bpo_router.py which
            # exec's into the correct server (BPO or M3 REST) based on MCP_DOMAIN.
            session = await stack.enter_async_context(
                create_client_and_connect(cfg, domain)
            )
            # Client-side checksum verification: confirm the server returned
            # the expected tools for this (capability_id, domain) pair.
            from environment.tool_checksums import verify_checksum
            raw_tools = (await session.list_tools()).tools
            verify_checksum(capability_id, domain, raw_tools)

            wrapper = MCPToolWrapper(session)
            tools = await wrapper.get_tools()
            tlog(f"  Loaded {len(tools)} tools for domain '{domain}'")

            # Format variants on empty results and output cut (0 = off, baseline behaviour)
            agent_tools = tools
            if max_variants > 0 or max_output_chars > 0:
                agent_tools = wrap_tools(tools, max_variants, max_output_chars)
            agent = _get_agent(capability_id, llm, agent_tools, top_k_tools, max_iterations, max_loop_retries, max_reply_tokens, tool_guidance)

            get_data_tool = next(
                (t for t in tools if t.name == "get_data"), None
            )

            # Run all queries for this domain
            for i, item in enumerate(tqdm(items,desc=f"[{capability_id}|{domain}]")):
                query_suffix = (
                    "..." if len(item.query) > 80 else ""
                )
                tlog(
                    f"\n  [{i+1}/{len(items)}]"
                    f" Query: {item.query[:80]}{query_suffix}"
                )

                # Pre-compute shortlisted tools before the agent runs so the
                # list is captured even when the agent times out or errors.
                if hasattr(agent, '_shortlister') and agent._shortlister is not None:
                    _shortlisted = [t.name for t in agent._shortlister.shortlist(item.query, agent._tools)]
                else:
                    _shortlisted = [t.name for t in tools]

                result = BenchmarkResult(
                    uuid=item.uuid,
                    domain=domain,
                    query=item.query,
                    turn_id=item.turn_id,
                    context=item.context,
                    all_tools=[t.name for t in tools],
                    shortlisted_tools=_shortlisted,
                )

                start_time = time.perf_counter()

                try:
                    if get_data_tool:
                        tlog(f"    Switching to universe: {item.uuid}")
                        data_result = await get_data_tool.ainvoke(
                            {"tool_universe_id": item.uuid}
                        )
                        parsed_data: DataPeek = json.loads(data_result)

                        # Handle MCP TextContent format
                        if isinstance(parsed_data, list) and parsed_data:
                            first_item = parsed_data[0]
                            if (
                                isinstance(first_item, dict)
                                and "text" in first_item
                            ):
                                parsed_data = json.loads(first_item["text"])
                            else:
                                parsed_data = first_item

                        if (
                            isinstance(parsed_data, dict)
                            and "error" in parsed_data
                        ):
                            raise RuntimeError(
                                f"Universe switch failed: {parsed_data['error']}"
                            )

                        tlog("    Universe loaded successfully")
                        assert isinstance(agent, LangGraphReActAgent)
                        agent._initial_data_handle = parsed_data["handle"]
                        agent._initial_data_peek = parsed_data
                        tlog(f"    Initial data handle: {agent._initial_data_handle}")

                    if capability_id in [4]:
                        if not item.context: # Single Turn Dialogues in Capability 4
                            response = await asyncio.wait_for(
                                agent.run(input=item.query, additional_instructions=item.additional_instructions),
                                timeout=AGENT_TIMEOUT_SECONDS
                            )
                        else:
                            response = await asyncio.wait_for(
                                agent.run(input=item.context, additional_instructions=item.additional_instructions),
                                timeout=AGENT_TIMEOUT_SECONDS
                            )
                    else:
                        response = await asyncio.wait_for(
                            agent.run(item.query),
                            timeout=AGENT_TIMEOUT_SECONDS
                        )                        

                    result.answer = response.content
                    result.tool_calls = response.tool_calls
                    _apply_output_formatter(result, formatter, tlog)
                    result.trajectory = response.trajectory
                    result.status = "success"
                    elapsed = time.perf_counter() - start_time
                    tlog(
                        f"    Status: success"
                        f" | Tools: {len(result.tool_calls)}"
                        f" | Trajectory steps:"
                        f" {len(result.trajectory)}"
                        f" | Time: {elapsed:.2f}s"
                    )
                    for tc in response.tool_calls:  # all the calls, also those the output formatter drops
                        if tc.get("variants_tried"):
                            tlog(
                                f"    Format variants: {tc['tool_name']}"
                                f" | tried={tc['variants_tried']}"
                                f" | outcome={tc['outcome']}"
                                f" | changed={tc['changed_args']}"
                            )
                        if tc.get("truncated"):
                            tlog(f"    Output cut: {tc['tool_name']} | {len(tc['result'])} chars")
                    if response.metadata:
                        tlog(f"    Interventions: {response.metadata}")
                    # Log the answer
                    answer_preview = (
                        result.answer[:200]
                        if result.answer else "(empty)"
                    )
                    ans_suffix = (
                        "..." if len(result.answer) > 200 else ""
                    )
                    tlog(
                        f"    Answer: {answer_preview}{ans_suffix}"
                    )
                    # Log trajectory summary
                    log_trajectory(result, tlog)
                    log_message_history(result, tlog)
                except asyncio.TimeoutError:
                    result.status = "error"
                    result.error = (
                        f"Agent timed out after"
                        f" {AGENT_TIMEOUT_SECONDS} seconds"
                    )
                    tlog(
                        f"    Status: timeout after"
                        f" {AGENT_TIMEOUT_SECONDS}s"
                    )
                except Exception as e:
                    import traceback
                    result.status = "error"
                    result.error = f"{type(e).__name__} "+str(e)
                    tlog(f"    Status: error | {type(e).__name__}: {str(e)[:200]}")
                    tlog(f"    Traceback: {traceback.format_exc()}")

                result.duration_s = time.perf_counter() - start_time
                results.append(result)

        tlog(f"\n  Server stopped for domain '{domain}'")
    except ExceptionGroup as eg:
        tlog(f"  Warning: Cleanup error (ignored): {eg}")
    except Exception as e:
        if "TaskGroup" in str(type(e).__name__) or "TaskGroup" in str(e):
            tlog(f"  Warning: Cleanup error (ignored): {e}")
        else:
            stop_mcp_server(cfg)
            raise

    return results


def _get_agent(capability_id: int, llm, tools, top_k_tools: int = 0, max_iterations: Optional[int] = None, max_loop_retries: int = 0, max_reply_tokens: int = 0, tool_guidance: bool = False) -> AgentInterface:
    """Return the appropriate agent for the given capability_id."""
    kwargs = dict(llm=llm, tools=tools, top_k_tools=top_k_tools, max_loop_retries=max_loop_retries, max_reply_tokens=max_reply_tokens, tool_guidance=tool_guidance)
    if max_iterations is not None:
        kwargs["max_iterations"] = max_iterations
    if capability_id == 1:
        kwargs["initial_data_handle"] = "placeholder"
    return LangGraphReActAgent(**kwargs)


async def run_capability(
    capability_id: int,
    cfg: MCPConnectionConfig,
    provider: str = "ollama",
    model: Optional[str] = None,
    max_samples_per_domain: Optional[int] = None,
    output_dir: Optional[str] = None,
    domains: Optional[List[str]] = None,
    max_variants: int = 0,
    max_loop_retries: int = 0,
    max_output_chars: int = 0,
    max_reply_tokens: int = 0,
    tool_guidance: bool = False,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
    restart: bool = False,
    temperature: float = 0.0,
    questions: Optional[Dict[str, List[str]]] = None,
    output_mode: str = "off",
) -> List[BenchmarkResult]:
    """Run benchmark for a given capability_id, iterating over all domain files."""

    if questions is not None:
        domains = list(questions)
    all_items, _ = load_benchmark_data(capability_id=capability_id, domains=domains)
    if questions is not None:
        wanted = {uuid for uuids in questions.values() for uuid in uuids}
        all_items = [item for item in all_items if item.uuid in wanted]
        if len(all_items) != len(wanted):
            raise ValueError(f"Found {len(all_items)} of the {len(wanted)} questions in the list")

    # Group items by domain
    items_by_domain: Dict[str, List[BenchmarkItem]] = {}
    for item in all_items:
        items_by_domain.setdefault(item.domain, []).append(item)

    domain_list = sorted(items_by_domain)

    # Create output dir early so the log file lives alongside the results
    out_dir = make_output_dir(capability_id, output_dir)
    tlog = CapabilityLogger(capability_id, out_dir / "run.log")

    tlog(f"Capability ID: {capability_id}")
    tlog(f"Mode: {cfg.mode}")
    tlog(f"Format variants: {f'on (max {max_variants})' if max_variants > 0 else 'off'}")
    tlog(f"Loop retry: {f'on (max {max_loop_retries})' if max_loop_retries > 0 else 'off'}")
    tlog(f"Truncate output: {f'on (max {max_output_chars} chars)' if max_output_chars > 0 else 'off'}")
    tlog(f"Anti loop: {f'on (max {max_reply_tokens} tokens per reply)' if max_reply_tokens > 0 else 'off'}")
    tlog(f"Tool guidance: {'on' if tool_guidance else 'off'}")
    tlog(f"Output mode: {output_mode}")
    if not cfg.command and cfg.mode == "stdio":
        tlog(f"Container name: {cfg.container_name}")
    tlog(f"Processing {len(domain_list)} domain(s): {domain_list}")

    # Skip domains that already have output files (resume support)
    completed = {p.stem for p in out_dir.glob("*.json")}
    if completed:
        skipped = [d for d in domain_list if d in completed]
        domain_list = [d for d in domain_list if d not in completed]
        tlog(f"Skipping {len(skipped)} already-completed domain(s): {skipped}")
        tlog(f"Remaining domain(s) to run: {domain_list}")

    if max_samples_per_domain:
        tlog(f"Max samples per domain: {max_samples_per_domain}")

    # Skip already-completed domains when restarting
    if restart:
        completed = {p.stem for p in out_dir.glob("*.json")}
        if completed:
            tlog(f"Restart mode: skipping {len(completed)} already-completed domain(s): {sorted(completed)}")
            domain_list = [d for d in domain_list if d not in completed]

    llm = create_llm(provider=provider, model=model, temperature=temperature)

    # Process each domain, writing output incrementally
    all_results: List[BenchmarkResult] = []
    for domain in domain_list:
        items = items_by_domain[domain]
        tlog(f"\nLoaded {len(items)} items for domain '{domain}'")

        domain_results = await run_benchmark_for_domain(
            domain=domain,
            items=items,
            cfg=cfg,
            capability_id=capability_id,
            llm=llm,
            max_samples=max_samples_per_domain,
            max_variants=max_variants,
            max_loop_retries=max_loop_retries,
            max_output_chars=max_output_chars,
            max_reply_tokens=max_reply_tokens,
            tool_guidance=tool_guidance,
            top_k_tools=top_k_tools,
            max_iterations=max_iterations,
            tlog=tlog,
            output_mode=output_mode,
        )
        all_results.extend(domain_results)
        save_results_ground_truth(domain_results, out_dir)
        save_tools_log(domain_results, out_dir)

    results = all_results

    # Summary
    successful = [r for r in results if r.status == "success"]
    failed = [r for r in results if r.status == "error"]

    tlog("\n" + "=" * 60)
    tlog("BENCHMARK SUMMARY")
    tlog("=" * 60)
    tlog(f"  Total items: {len(results)}")
    tlog(f"  Successful: {len(successful)}")
    tlog(f"  Failed: {len(failed)}")
    tlog(f"  Log file: {out_dir / 'run.log'}")
    tlog.close()

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Runner for MCP Server"
    )
    parser.add_argument(
        "--capability_id",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4],
        required=True,
        help="Capability ID to run, must be one of [1, 2, 3, 4]"
    )
    parser.add_argument(
        "--domain",
        type=str,
        action="append",
        default=None,
        help=(
            "Domain(s) to process"
            " (can specify multiple times, default: all domains)"
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=list(VALID_SPLITS),
        default=None,
        help="Load domains from configs/splits.json (dev, dev_ablation, or holdout)",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List available tools for the specified domain(s) and exit"
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run multiple capability_ids in parallel using asyncio.gather (default: sequential)"
    )
    parser.add_argument(
        "--max-samples-per-domain",
        type=int,
        default=None,
        help="Maximum number of benchmark items per domain (default: all)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (default: output/capability_{id}_{timestamp}/ in CWD)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="ollama",
        choices=[
            "anthropic", "openai", "ollama",
            "litellm", "watsonx", "rits",
        ],
        help="LLM provider to use (default: ollama)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default: provider-specific default)"
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="JSON file with the questions to run (default: all the questions of the domains)",
    )
    parser.add_argument(
        "--top-k-tools",
        type=int,
        default=128,
        help="Enable tool shortlisting: keep top-k tools per query"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum agent iterations per query (default: 10 for task 1, provider default otherwise)"
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help=(
            "Resume a previous run: skip domains whose output file already"
            " exists in the output directory (requires --output to point"
            " to a previous run's directory)"
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=DEFAULT_MCP_CONFIG,
        help=(
            f"Path to MCP connection config YAML file"
            f" (default: {DEFAULT_MCP_CONFIG})"
        ),
    )
    parser.add_argument(
        "--phoenix",
        action="store_true",
        default=False,
        help=(
            "Enable Phoenix/Arize OTEL tracing. "
            "Requires arize-phoenix-otel and openinference-instrumentation-langchain. "
            "Start Phoenix with: docker compose --profile phoenix up -d"
        ),
    )
    parser.add_argument(
        "--format-variants",
        action="store_true",
        help="When a tool returns no data, retry it changing the upper/lower case of the text arguments (default: off)",
    )
    parser.add_argument(
        "--max-variants",
        type=int,
        default=DEFAULT_MAX_VARIANTS,
        help=f"Max extra calls per tool call with --format-variants (default: {DEFAULT_MAX_VARIANTS})",
    )
    parser.add_argument(
        "--loop-retry",
        action="store_true",
        help="When the LLM finishes without data, send it back into the loop (default: off)",
    )
    parser.add_argument(
        "--max-loop-retries",
        type=int,
        default=DEFAULT_MAX_LOOP_RETRIES,
        help=f"Max times the LLM is sent back with --loop-retry (default: {DEFAULT_MAX_LOOP_RETRIES})",
    )
    parser.add_argument(
        "--truncate-output",
        action="store_true",
        help="Give the LLM only the beginning of very long tool results (default: off)",
    )
    parser.add_argument(
        "--max-output-chars",
        type=int,
        default=DEFAULT_MAX_OUTPUT_CHARS,
        help=f"Characters kept with --truncate-output (default: {DEFAULT_MAX_OUTPUT_CHARS})",
    )
    parser.add_argument(
        "--anti-loop",
        action="store_true",
        help="Limit the length of LLM replies and do not execute repeated tool calls (default: off)",
    )
    parser.add_argument(
        "--max-reply-tokens",
        type=int,
        default=DEFAULT_MAX_REPLY_TOKENS,
        help=f"Max tokens per LLM reply with --anti-loop (default: {DEFAULT_MAX_REPLY_TOKENS})",
    )
    parser.add_argument(
        "--tool-guidance",
        action="store_true",
        help="Ask the LLM to compare the best tools in writing before its first call (default: off)",
    )
    parser.add_argument(
        "--phoenix-endpoint",
        type=str,
        default="http://localhost:6006/v1/traces",
        help=(
            "Phoenix OTLP HTTP endpoint (default: http://localhost:6006/v1/traces). "
            "Only used when --phoenix is set."
        ),
    )
    parser.add_argument(
        "--phoenix-project",
        type=str,
        default="enterprise-benchmark",
        help="Phoenix project name for grouping traces (default: enterprise-benchmark)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM temperature (default: 0.0)"
    )
    parser.add_argument(
        "--output-mode",
        type=str,
        choices=["off", "raw", "clean"],
        default="off",
        help="Direct tool output mode: off (baseline), raw (JSON), or clean (text)",
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    capability_ids = args.capability_id  # list of ints now

    if args.split and args.domain:
        parser.error("Use either --domain or --split, not both.")
    resolved_domains = load_split_domains(args.split) if args.split else args.domain

    mode = "parallel" if args.parallel and len(capability_ids) > 1 else "sequential"
    print("="*60)
    print(f"Benchmark Runner ({mode}, capabilities: {capability_ids})")
    print("="*60)

    if args.phoenix:
        tracing_ok = _setup_phoenix(
            endpoint=args.phoenix_endpoint,
            project_name=args.phoenix_project,
        )
        if tracing_ok:
            print(f"Phoenix tracing enabled → {args.phoenix_endpoint}")
        else:
            print("Phoenix tracing unavailable — continuing without it.")

    # Load MCP connection config from YAML
    mcp_configs = load_mcp_config(args.mcp_config)

    def _make_run_task_coro(tid: int):
        task_cfg = mcp_configs.get(tid, MCPConnectionConfig())
        return run_capability(
            capability_id=tid,
            cfg=task_cfg,
            provider=args.provider,
            model=args.model,
            max_samples_per_domain=args.max_samples_per_domain,
            max_variants=args.max_variants if args.format_variants else 0,
            max_loop_retries=args.max_loop_retries if args.loop_retry else 0,
            max_output_chars=args.max_output_chars if args.truncate_output else 0,
            max_reply_tokens=args.max_reply_tokens if args.anti_loop else 0,
            tool_guidance=args.tool_guidance,
            output_dir=args.output,
            domains=resolved_domains,
            top_k_tools=args.top_k_tools,
            max_iterations=args.max_iterations,
            restart=args.restart,
            temperature=args.temperature,
            questions=load_question_list(args.questions) if args.questions else None,
            output_mode=args.output_mode,
        )

    def _make_list_tools_coro(tid: int):
        task_cfg = mcp_configs.get(tid, MCPConnectionConfig())
        return list_tools_for_domains(
            capability_id=tid,
            cfg=task_cfg,
            domains=resolved_domains,
        )

    # Handle --list-tools mode
    if args.list_tools:
        async def _list_all():
            coros = [_make_list_tools_coro(tid) for tid in capability_ids]
            if args.parallel and len(coros) > 1:
                await asyncio.gather(*coros)
            else:
                for c in coros:
                    await c
        asyncio.run(_list_all())
        return

    # Run tasks
    async def _run_all():
        coros = [_make_run_task_coro(tid) for tid in capability_ids]
        if args.parallel and len(coros) > 1:
            await asyncio.gather(*coros)
        else:
            for c in coros:
                await c

    asyncio.run(_run_all())


if __name__ == "__main__":
    main()

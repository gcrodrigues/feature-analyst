"""search_docs: the documentation index as a tool the agent can decide to call."""

from collections.abc import Callable
from pathlib import Path

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, Field

from feature_analyst.agent_tools import AgentTool, ToolOutput
from feature_analyst.doc_index import Connection, DocIndex, DocMatch, search
from feature_analyst.openrouter import EmbeddingResult, OpenRouterError, embed
from feature_analyst.tools import ToolError

TOP_K = 5

EmbedFn = Callable[[list[str]], EmbeddingResult]


class SearchDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        description="What you want to know, as a question or a short description.",
    )


def make_embed_fn(client: httpx.Client, model: str) -> EmbedFn:
    def embed_fn(texts: list[str]) -> EmbeddingResult:
        return embed(client, model, texts)

    return embed_fn


def format_matches(matches: list[DocMatch]) -> str:
    return "\n\n".join(
        f"[{position}] file: {match.file}\nsection: {match.section}\n\n{match.content}"
        for position, match in enumerate(matches, start=1)
    )


def make_search_docs(conn: Connection, index: DocIndex, embed_fn: EmbedFn) -> AgentTool:
    """Build the tool for one index.

    The other tools only need the repository folder. This one also needs a database
    connection and an embedding model, which `run` keeps from this function's scope.
    """

    def run(_root: Path, args: SearchDocsArgs) -> ToolOutput:
        try:
            embedded = embed_fn([args.query])
            matches = search(conn, index, embedded.vectors[0], TOP_K)
        except (OpenRouterError, psycopg.Error) as exc:
            raise ToolError(f"documentation search failed: {exc}") from exc
        if not matches:
            return ToolOutput("The documentation index is empty.", cost=embedded.cost)
        return ToolOutput(
            format_matches(matches),
            sections=tuple(dict.fromkeys((m.file, m.section) for m in matches)),
            cost=embedded.cost,
        )

    return AgentTool(
        name="search_docs",
        description=(
            f"Search the repository's documentation by meaning. Returns the {TOP_K} "
            "closest passages, each with its file and section."
        ),
        args_model=SearchDocsArgs,
        run=run,
    )

from typing import Any
import httpx
from fastmcp import FastMCP

# FastMCP server
mcp = FastMCP("DeepResearchTools")


# HTTP helper
async def fetch_json(
    url: str,
    params: dict[str, Any] | None = None,
) -> Any:
    """
    Small helper for public HTTP APIs.

    In production, add:
    - retries
    - rate limiting
    - caching
    - authentication
    - request tracing
    """

    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=True,
        headers={"User-Agent": ("DeepResearchAgent/0.1 " "(research project)")},
    ) as client:

        response = await client.get(
            url,
            params=params,
        )
        response.raise_for_status()

        return response.json()


# WEB SEARCH
@mcp.tool()
async def web_search(
    query: str,
) -> dict:
    """
    General web search.
    For this MVP we use DuckDuckGo's public HTML endpoint.
    Replace this with a production search provider later.
    """

    url = "https://html.duckduckgo.com/html/"

    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=True,
        headers={"User-Agent": ("Mozilla/5.0 " "(compatible; DeepResearchAgent/0.1)")},
    ) as client:

        response = await client.get(
            url,
            params={
                "q": query,
            },
        )

        response.raise_for_status()
        html = response.text

    # We intentionally avoid a heavy HTML parser dependency.
    #
    # This is an MVP extraction method.
    #
    # Replace with BeautifulSoup/readability or a real search
    # API for production.

    return {
        "query": query,
        "raw_results": html[:20_000],
        "source": "DuckDuckGo HTML",
    }


# ACADEMIC SEARCH
@mcp.tool()
async def academic_search(
    query: str,
) -> dict:
    """
    Search arXiv.

    arXiv exposes a public API suitable for an MVP.
    """

    url = "https://export.arxiv.org/api/query"

    async with httpx.AsyncClient(timeout=20) as client:

        response = await client.get(
            url,
            params={
                "search_query": (f"all:{query}"),
                "start": 0,
                "max_results": 8,
            },
        )

        response.raise_for_status()
        text = response.text

    return {
        "query": query,
        "source": "arXiv",
        "results": text[:30_000],
    }


# NEWS
@mcp.tool()
async def news_search(
    query: str,
) -> dict:
    """
    Search recent news using GDELT.
    GDELT provides a public research-oriented news API.
    """

    url = "https://api.gdeltproject.org/api/v2/doc/doc"

    data = await fetch_json(
        url,
        params={
            "query": query,
            "mode": "artlist",
            "maxrecords": 20,
            "format": "json",
        },
    )

    return {
        "query": query,
        "source": "GDELT",
        "results": data,
    }


# STATISTICS
@mcp.tool()
async def get_statistics(
    query: str,
) -> dict:
    """
    Statistics search.
    This MVP uses the World Bank API.

    A production version should map user questions to
    specific indicators instead of using a generic query.
    """

    # Example search over World Bank indicators.
    url = "https://api.worldbank.org/v2/" "indicator"

    async with httpx.AsyncClient(timeout=20) as client:

        response = await client.get(
            url,
            params={
                "format": "json",
                "per_page": 20,
            },
        )

        response.raise_for_status()
        data = response.json()

    return {
        "query": query,
        "source": "World Bank",
        "results": data,
    }


# SPECIALIST WRAPPERS
@mcp.tool()
async def technical_search(
    query: str,
) -> dict:
    """
    Technical research.
    Currently delegates to general web search.
    """

    return await web_search(f"technical software engineering {query}")


@mcp.tool()
async def industry_search(
    query: str,
) -> dict:
    """
    Industry research.
    """

    return await web_search(f"industry market companies {query}")


@mcp.tool()
async def policy_search(
    query: str,
) -> dict:
    """
    Policy research.
    """

    return await web_search(f"government policy regulation official {query}")


@mcp.tool()
async def financial_search(
    query: str,
) -> dict:
    """
    Financial research.
    """

    return await web_search(f"financial economic market data {query}")


@mcp.tool()
async def contrarian_search(
    query: str,
) -> dict:
    """
    Specifically searches for criticism and opposing views.
    """

    return await web_search(f"criticism limitations problems opposing views {query}")


# RUN SERVER
if __name__ == "__main__":

    # Streamable HTTP is the preferred transport for remote
    # MCP deployments.
    #
    # For local development we bind to localhost.
    #
    # FastMCP exposes the /mcp endpoint.

    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8001,
    )

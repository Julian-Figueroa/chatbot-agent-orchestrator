import asyncio
from tavily import TavilyClient
from app.config import settings

client = TavilyClient(api_key=settings.tavily_api_key)

SEARCH_TIMEOUT = 15.0  # seconds per query

async def search_web_async(query: str, max_results: int = 3) -> list:
    try:
        response = await asyncio.wait_for(
            asyncio.to_thread(client.search, query, max_results=max_results),
            timeout=SEARCH_TIMEOUT,
        )
        return [
            {"url": r["url"], "content": r["content"], "title": r.get("title", "")}
            for r in response.get("results", [])
        ]
    except asyncio.TimeoutError:
        print(f"Search timeout ({SEARCH_TIMEOUT}s) for query: '{query}'")
        return []
    except Exception as e:
        print(f"Search error for query '{query}': {e}")
        return []


def search_web(query: str, max_results: int = 3) -> list:
    """Synchronous wrapper kept for compatibility."""
    return asyncio.run(search_web_async(query, max_results))

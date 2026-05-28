from tavily import TavilyClient
from app.config import settings

client = TavilyClient(api_key=settings.tavily_api_key)

def search_web(query: str, max_results: int = 5) -> list:
  """Search on the web and return the list of {url, content, title}"""
  try:
    response = client.search(query, max_results=max_results)
    return [
      {
        "url": r["url"],
        "content": r["content"],
        "title": r.get("title", "")
      }
      for r in response.get("results", [])
    ]
  except Exception as e:
    print(f"Search error: {e}")
    return []
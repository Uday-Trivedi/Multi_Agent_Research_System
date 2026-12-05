from langchain.tools import tool
import requests
from bs4 import BeautifulSoup

from tavily import TavilyClient

import os
from dotenv import load_dotenv
load_dotenv()

from rich import print

'''Creating the First tool to get live links from Tavily API'''

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str: #meaning i am going to get a query of a string and i am going to return a string of the result of the query from Tavily API.
    
    """Search the web for recent and reliable information on a topic. Returns Titles, URLs and snippets."""
    results = tavily.search(query=query, max_results=5)

    out = [] #this will store the results  and all maal masala that we want like title, url, snippet etc.

    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )

    return "\n----------------------------------------\n".join(out)
print(web_search.invoke("latest news on war and Iran"))



'''Creating the second tool to extract the website data from links gotten from Tavily API by scraping the html of inspect using BeautifulSoup'''

@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper Reading."""

    #agar url hit nahi hui isliye try and except lagao
    
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")

        #ab bekar ka maal from html code nikal feko like script, style, header, footer, nav, aside, noscript
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()  #nikal feko

        return soup.get_text(separator=" ", strip=True) [:3000] #sirf text extract karo
    
    except Exception as e:
        return f"Could not Scrape the URL: {str(e)}"
    
print(scrape_url.invoke("https://www.aljazeera.com/news/liveblog/2026/12/5/iran-war-live-yemens-houthis-target-riyadh-for-third-consecutive-night"))





   

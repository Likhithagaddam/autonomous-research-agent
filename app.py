import gradio as gr
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from openai import OpenAI

client = OpenAI()

def search_web(query):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=3):
            results.append(r["href"])
    return results


def scrape_text(url):
    try:
        res = requests.get(url, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join([p.text for p in paragraphs])
        return text[:3000]
    except:
        return ""


def research_agent(query):

    links = search_web(query)

    content = ""
    for link in links:
        content += scrape_text(link)

    prompt = f"""
    Answer the question: {query}

    Using this information:
    {content}

    Provide a short research summary with key insights.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


def run_agent(query):
    return research_agent(query)


demo = gr.Interface(
    fn=run_agent,
    inputs="text",
    outputs="text",
    title="Autonomous Research Agent",
    description="AI agent that searches the web and generates research summaries."
)

demo.launch()
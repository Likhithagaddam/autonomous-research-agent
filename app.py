import gradio as gr
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Search the web
def search_web(query):
    links = []
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
        for r in results:
            links.append(r["href"])
    return links


# Scrape article content
def scrape_article(url):
    try:
        res = requests.get(url, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join([p.text for p in paragraphs])
        return text[:2500]
    except:
        return ""


# Generate research report
def generate_report(query, content):

    prompt = f"""
You are an AI research assistant.

Question:
{query}

Information:
{content}

Create a structured research report with:
1. Summary
2. Key Insights
3. Important Concepts
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# Main agent function
def research_agent(query):

    links = search_web(query)

    combined_text = ""
    for link in links:
        article = scrape_article(link)
        combined_text += article

    report = generate_report(query, combined_text)

    sources = "\n".join([f"{i+1}. {link}" for i, link in enumerate(links)])

    return report + "\n\n🔗 Sources Used:\n" + sources


# Gradio interface
demo = gr.Interface(
    fn=research_agent,
    inputs=gr.Textbox(
    label="Research Question",
    placeholder="Example: Latest trends in agentic AI"
    ),
    outputs=gr.Textbox(label="Research Report"),
    title="Autonomous Research Agent",
    description="AI agent that searches the web, analyzes information, and generates research reports."
)

demo.launch()
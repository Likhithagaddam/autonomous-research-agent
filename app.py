import gradio as gr
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Search the web
def search_web(query):

    links = []

    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)

        for r in results:
            if "href" in r:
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

Research Question:
{query}

Information gathered from multiple web sources:
{content}

Create a professional research report with:

1. Overview
2. Key Insights
3. Important Techniques or Concepts
4. Future Trends
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# Main agent function
def research_agent(query):

    links = search_web(query)

    articles = []

    for link in links:
        article = scrape_article(link)
        if article:
            articles.append(article)

    combined_text = "\n".join(articles)

    # If no content found
    if not combined_text:
        return "No useful content found from web sources."

    report = generate_report(query, combined_text)

    sources = "\n".join([f"{i+1}. {link}" for i, link in enumerate(links)])

    if not sources:
        sources = "No sources found."

    final_output = f"""
📊 Research Report

{report}

🔗 Sources Used
{sources}
"""

    return final_output


# Gradio interface
demo = gr.Interface(
    fn=research_agent,
    inputs=gr.Textbox(
        label="Research Question",
        placeholder="Example: Latest trends in Agentic AI"
    ),
    outputs=gr.Textbox(label="AI Research Report"),
    title="Autonomous Research Agent",
    description="Multi-agent AI system that performs web research and generates structured reports."
)

demo.launch()
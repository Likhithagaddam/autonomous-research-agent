import gradio as gr
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def search_web(query):
    links = []
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
        for r in results:
            if "href" in r:
                links.append(r["href"])
    return links

def scrape_article(url):
    try:
        res = requests.get(url, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join([p.text for p in paragraphs])
        return text[:1500]  # reduced from 2500
    except:
        return ""

def generate_report(query, content):
    prompt = f"""You are an AI research assistant.
Research Question: {query}

Information from web sources:
{content}

Write a research report with:
1. Overview
2. Key Insights
3. Important Concepts
4. Future Trends"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def research_agent(query):
    links = search_web(query)
    articles = []
    for link in links:
        article = scrape_article(link)
        if article:
            articles.append(article)

    combined_text = "\n".join(articles)

    if not combined_text:
        return "No useful content found from web sources."

    # Truncate to 3000 words to stay well under token limit
    words = combined_text.split()
    truncated_text = " ".join(words[:3000])

    report = generate_report(query, truncated_text)
    sources = "\n".join([f"{i+1}. {link}" for i, link in enumerate(links)])

    return f"📊 Research Report\n\n{report}\n\n🔗 Sources Used\n{sources}"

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
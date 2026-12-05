'''here we will create 2 agents and 2 chains thats it'''
'''only defining will be done here and calling will be done in pipeline.py'''
'''not using create_react_agent since it is outdated insted using create_agnet'''

# Using create_agent() instead of prompt-driven create_react_agent becuase create_agent():
# Previously using create_react_agent(), Everything—your question, the list of tools, formatting rules, etc was bundled together as plain text inside the prompt sent to the LLM.
# Now using create_agent(), Your user/system prompt still goes to the LLM, while the tool schemas are sent separately in the API's dedicated tools

# objects instead of forcing text-format parsing, and lets LangGraph's

# state machine manage the loop instead of prompting think->act->observe.

# dive deep

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash", temperature = 0)

'''Creating SearchAgent connected with web_search tool'''

def build_search_agent():
    return create_agent(
        model = llm,
        tools = [web_search]
    )

'''Creating ReaderAgent connected with scrape_url tool'''

def build_reader_agent():
    return create_agent(
        model = llm,
        tools = [scrape_url]
    )

'''Creating WriterChain'''

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.""")
])


writer_chain = writer_prompt | llm | StrOutputParser()

'''Creating a CriticChain'''

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...""")
])


critic_chain = critic_prompt | llm | StrOutputParser()




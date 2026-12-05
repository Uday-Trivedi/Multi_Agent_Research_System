'''Orchestration is done here'''

'''A dictionary named state will be storing the response of SearchAgent, ReaderAgent, WriterChain, CriticChain'''

from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain


def run_research_pipeline(topic : str) -> dict:

    state = {}

    # SearchAgent working
    print("\n"+"="*50) #to print ====
    print("Step 1: SearchAgent is working...")
    print("="*50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about the topic '{topic}'")]
    }) 

    state["search_results"] = search_result['messages'][-1].content  # -1 cuz to fetch last item of the list which is teh response by the agent

    print("\n search result ", state['search_results'])


    # ReaderAgent working
    print("\n"+"="*50) #to print ====
    print("Step 2: ReaderAgent is scraping top resources...")
    print("="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:800]}"
        )]
    })

    state["scraped_content"] = reader_result['messages'][-1].content

    print ("\nScraped content from the top resource: ", state['scraped_content'][:800])

    # writer_chain working
    print("\n"+"="*50) #to print ====
    print("Step 3: WriterChain is generating the final report...")
    print("="*50)# writer_chain = build_writer_chain()

    result_combined = (
        f"SEARCH RESULTS: \n {state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic" : topic,
        "research" : result_combined
    })

    print("\n Final Research Report: ", state['report'])

    # critic_chain working
    print("\n"+"="*50) #to print ====
    print("Step 4: CriticChain is reviewing the report...")
    print("="*50)

    state["feedback"] = critic_chain.invoke({
        "report" : state['report']
    })

    print("\n Critic Report ", state['feedback'])

    return state


if __name__ == "__main__":
    topic = input("\nEnter the Research Topic: ")
    final_state = run_research_pipeline(topic)


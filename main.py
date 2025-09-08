from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from uipath_langchain.chat.models import UiPathChat
from langgraph.graph import START, END, StateGraph, MessagesState
from uipath_langchain.embeddings import UiPathOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

embed_model = UiPathOpenAIEmbeddings(model="text-embedding-ada-002")

llm_model = UiPathChat(
        model="anthropic.claude-3-7-sonnet-20250219-v1:0",
        temperature=0,
        max_tokens=4097,
        timeout=None,
        max_retries=2
    )

class GraphInput(BaseModel):
    youtube_url: str
    user_query: str

class GraphOutput(BaseModel):
    user_query_summary: str

class GraphState(MessagesState):
    youtube_url: str
    user_query: str
    user_query_summary: str

def prepare_input(state: GraphInput) -> GraphState:
    return GraphState(
        youtube_url=state.youtube_url,
        user_query=state.user_query,
    )

def generate_answer_for_query(state: GraphState) -> GraphOutput:
    loader = YoutubeLoader.from_youtube_url(state["youtube_url"])
    transcript = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(transcript)

    db = FAISS.from_documents(docs,embed_model)

    docs = db.similarity_search(state["user_query"], k=4)
    docs_page_content = " ".join([d.page_content for d in docs])

    prompt = PromptTemplate(
        input_variables=["question", docs],
        template="""
        You are a helpful youtube assistant that can answer questions about videos based on the video's transcript.

        Answer the following question: {question}
        By searching the following video transcript: {docs}

        Only use the factual information from the transcript to answer the question.

        If you feel like you don't have enough information to answer the question, say "I don't know".

        Your answers should be deatiled.
        """,
    )
    chain = LLMChain(llm=llm_model, prompt=prompt)
    response = chain.run(question=state["user_query"], docs=docs_page_content)
    return GraphOutput(user_query_summary = response)

"""Process a support ticket through the workflow."""

builder = StateGraph(GraphState, input=GraphInput, output=GraphOutput)

builder.add_node("prepare_input", prepare_input)
builder.add_node("generate_answer_for_query", generate_answer_for_query)

builder.add_edge(START, "prepare_input")
builder.add_edge("prepare_input", "generate_answer_for_query")
builder.add_edge("generate_answer_for_query", END)

graph = builder.compile()
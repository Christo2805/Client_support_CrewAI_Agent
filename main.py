
import os
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from crewai_tools import SerperDevTool
from crewai.flow.flow import Flow, start, listen, router
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

PDF_FOLDER = BASE_DIR / "knowledge_base"
FAISS_FOLDER = BASE_DIR / "vectorstore"
OUTPUT_FOLDER = BASE_DIR / "output"

PDF_FOLDER.mkdir(exist_ok=True)
FAISS_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is missing in .env")

if not os.getenv("SERPER_API_KEY"):
    raise ValueError("SERPER_API_KEY is missing in .env")

llm = LLM(
    model="openai/gpt-4o-mini",
    temperature=0.2
)


# =====================================================
# 2. FAISS RAG CONFIGURATION
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


def create_or_load_faiss():

    index_file = FAISS_FOLDER / "index.faiss"

    if index_file.exists():

        print("Loading existing FAISS database...")

        return FAISS.load_local(
            str(FAISS_FOLDER),
            embeddings,
            allow_dangerous_deserialization=True
        )

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "Place at least one PDF inside knowledge_base folder."
        )

    documents = []

    for pdf in pdf_files:

        loader = PyPDFLoader(str(pdf))
        documents.extend(loader.load())

        print(f"Loaded PDF: {pdf.name}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No readable text found in PDFs.")

    print(f"Total chunks: {len(chunks)}")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(str(FAISS_FOLDER))

    print("FAISS database created successfully.")

    return vectorstore


# =====================================================
# 3. RAG SEARCH TOOL
# =====================================================

vectorstore = create_or_load_faiss()


@tool("Company FAISS RAG Search")
def company_rag_tool(query: str) -> str:
    """
    Search the company PDF knowledge base using FAISS.
    Returns relevant passages or ANSWER_NOT_FOUND.
    """

    results = vectorstore.similarity_search_with_score(
        query,
        k=4
    )

    if not results:
        return "ANSWER_NOT_FOUND"

    best_document, best_score = results[0]

    # Initial squared L2 distance threshold.
    # Calibrate against real customer questions.
    threshold = 1.2

    if best_score > threshold:
        return "ANSWER_NOT_FOUND"

    relevant_context = []

    for document, score in results:

        if score <= threshold:

            source = Path(
                document.metadata.get("source", "Unknown")
            ).name

            page = document.metadata.get("page", "Unknown")

            relevant_context.append(
                f"Source: {source}, Page: {page}\n"
                f"{document.page_content}"
            )

    if not relevant_context:
        return "ANSWER_NOT_FOUND"

    return "\n\n".join(relevant_context)


# =====================================================
# 4. WEB SEARCH TOOL
# =====================================================

web_search_tool = SerperDevTool()


# =====================================================
# 5. AGENT 1 - RAG CUSTOMER SUPPORT AGENT
# =====================================================

rag_agent = Agent(
    role="Customer Support Knowledge Base Specialist",

    goal=(
        "Answer customer questions using only "
        "the company's FAISS knowledge base."
    ),

    backstory=(
        "You are an experienced customer support specialist. "
        "You carefully search company documents and provide "
        "accurate answers. Never invent company policies. "
        "If the retrieved information is insufficient, "
        "return exactly ANSWER_NOT_FOUND."
    ),

    tools=[company_rag_tool],

    llm=llm,

    verbose=True
)


# =====================================================
# 6. AGENT 2 - WEB RESEARCH AGENT
# =====================================================

web_agent = Agent(
    role="Customer Support Web Research Specialist",

    goal=(
        "Find reliable external information when "
        "the company knowledge base cannot answer."
    ),

    backstory=(
        "You are a web research specialist. "
        "You search trustworthy websites, verify information, "
        "and provide a clear answer with source URLs. "
        "Never present external information as official "
        "company policy."
    ),

    tools=[web_search_tool],

    llm=llm,

    verbose=True
)


# =====================================================
# 7. AGENT 3 - STORAGE AGENT
# =====================================================

storage_agent = Agent(
    role="Customer Support Record Manager",

    goal=(
        "Organize and store the customer question, "
        "RAG answer, web answer and final answer."
    ),

    backstory=(
        "You maintain accurate customer support records. "
        "Preserve the answers and their sources without "
        "changing their meaning."
    ),

    llm=llm,

    verbose=True
)


# =====================================================
# 8. FLOW STATE
# =====================================================

class SupportState(BaseModel):

    customer_question: str = ""

    rag_answer: str = ""

    web_answer: str = ""

    final_answer: str = ""

    status: str = ""


# =====================================================
# 9. CREWAI FLOW
# =====================================================

class CustomerSupportFlow(Flow[SupportState]):

    # AGENT 1: RAG SEARCH

    @start()
    def rag_support(self):

        print("\nAgent 1: Searching FAISS knowledge base...")

        task = Task(
            description=(
                f"Customer question: "
                f"{self.state.customer_question}\n\n"

                "Use Company FAISS RAG Search tool. "
                "Answer using retrieved company information only. "
                "If no sufficiently relevant answer is found, "
                "return exactly ANSWER_NOT_FOUND. "
                "Do not guess."
            ),

            expected_output=(
                "A customer-friendly answer based on company "
                "documents, or exactly ANSWER_NOT_FOUND."
            ),

            agent=rag_agent
        )

        crew = Crew(
            agents=[rag_agent],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()

        self.state.rag_answer = str(result).strip()

        if "ANSWER_NOT_FOUND" in self.state.rag_answer:
            self.state.status = "NOT_FOUND"
        else:
            self.state.status = "FOUND"

        print("\nRAG RESULT:")
        print(self.state.rag_answer)

    # ROUTE BASED ON RAG RESULT

    @router(rag_support)
    def check_rag_result(self):

        if self.state.status == "FOUND":
            return "store"

        return "web_search"

    # AGENT 2: WEB SEARCH

    @listen("web_search")
    def web_research(self):

        print("\nAgent 2: Searching the web...")

        task = Task(
            description=(
                f"Customer question: "
                f"{self.state.customer_question}\n\n"

                f"RAG result: {self.state.rag_answer}\n\n"

                "Research the unanswered question using "
                "your web search tool. Provide a concise, "
                "accurate answer with source URLs. "
                "If reliable information cannot be found, "
                "say so. Do not invent company policies."
            ),

            expected_output=(
                "A researched answer with source URLs, "
                "or a clear statement that information "
                "could not be verified."
            ),

            agent=web_agent
        )

        crew = Crew(
            agents=[web_agent],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()

        self.state.web_answer = str(result).strip()

        self.state.final_answer = self.state.web_answer

    # AGENT 3: STORE ANSWERS

    @listen("store")
    def save_rag_answer(self):

        self.state.final_answer = self.state.rag_answer

        self.save_customer_record()

    @listen("web_search")
    def save_web_answer(self, result=None):

        # This method is intentionally not used.
        # Web search storage happens through the
        # after_web_search method below.

        pass

    @listen(web_research)
    def after_web_search(self):

        self.save_customer_record()

    def save_customer_record(self):

        print("\nAgent 3: Saving customer support record...")

        task = Task(
            description=(
                f"Customer question:\n"
                f"{self.state.customer_question}\n\n"

                f"RAG answer:\n"
                f"{self.state.rag_answer}\n\n"

                f"Web answer:\n"
                f"{self.state.web_answer or 'Not required'}\n\n"

                f"Final customer answer:\n"
                f"{self.state.final_answer}\n\n"

                "Prepare a clean customer support record. "
                "Preserve all factual details and source URLs."
            ),

            expected_output=(
                "A properly formatted customer support "
                "record containing all available answers."
            ),

            agent=storage_agent
        )

        crew = Crew(
            agents=[storage_agent],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()

        log_file = OUTPUT_FOLDER / "customer_support_logs.txt"

        with open(log_file, "a", encoding="utf-8") as file:

            file.write("\n" + "=" * 60 + "\n")

            file.write(
                f"Date: {datetime.now()}\n"
            )

            file.write(
                f"Customer Question:\n"
                f"{self.state.customer_question}\n\n"
            )

            file.write(
                f"RAG Answer:\n"
                f"{self.state.rag_answer}\n\n"
            )

            file.write(
                f"Web Answer:\n"
                f"{self.state.web_answer or 'Not required'}\n\n"
            )

            file.write(
                f"Final Answer:\n"
                f"{self.state.final_answer}\n\n"
            )

            file.write(
                f"Storage Agent Record:\n{result}\n"
            )

        print(f"\nRecord saved: {log_file}")

    # DISPLAY FINAL ANSWER

    @listen(save_customer_record)
    def display_answer(self):

        print("\n" + "=" * 60)

        print("CUSTOMER SUPPORT FINAL ANSWER")

        print("=" * 60)

        print(self.state.final_answer)

        print("=" * 60)


# =====================================================
# 10. MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    print("\nCUSTOMER SUPPORT MULTI-AGENT SYSTEM")

    print("----------------------------------")

    question = input(
        "\nEnter your customer question: "
    ).strip()

    if not question:
        print("Please enter a valid question.")

    else:

        flow = CustomerSupportFlow()

        flow.kickoff(
            inputs={
                "customer_question": question
            }
        )

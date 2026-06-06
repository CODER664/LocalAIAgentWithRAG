from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Use a slightly more capable model if available, or stick to llama3.2:1b
model = OllamaLLM(model="llama3.2:1b", temperature=0)
template = """
You are a restaurant critic assistant. 
Use ONLY the following reviews to answer the question. 
If the information (like a specific ingredient or reason) is not in the reviews, say "I cannot confirm that from the reviews." 
Do not guess or invent details. Always cite the document index (e.g., [1], [2]) to support your claims. When evaluating data trends, explicitly highlight contradictions. If some reviews indicate inconsistency while others indicate improvement, do not force a 'no change' conclusion. Instead, present the conflict clearly, noting the dates of the reviews to show how sentiment might have shifted.

CONTEXT (REVIEWS):
{reviews}

QUESTION:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n" + "="*30)
    question = input("Ask your question (q to quit): ")
    if question.lower() == "q":
        break
    
    # Retrieval
    reviews = retriever.invoke(question)
    
    # Debug
    print(f"\n[DEBUG] Retrieved {len(reviews)} reviews:")
    for i, r in enumerate(reviews):
        print(f"[{i+1}] {r.page_content[:80]}...")
    
    # Generation
    print("\nGenerating...")
    result = chain.invoke({"reviews": reviews, "question": question})
    
    print("\n--- ANSWER ---")
    print(result)
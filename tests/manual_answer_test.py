
from src.agents.answer_generator import AnswerGenerator

generator = AnswerGenerator(
    model="gemma3:4b",
    timeout=45,
)

question = "What is a vector database and how does it support RAG?"

evidence = [
    {
        "source_type": "documents",
        "source_name": "RAG Technical Notes",
        "title": "Vector Databases",
        "content": (
            "A vector database stores vector embeddings and supports "
            "similarity search. In Retrieval-Augmented Generation (RAG), "
            "it retrieves relevant information based on semantic "
            "similarity to a user query."
        ),
    },
    {
        "source_type": "documents",
        "source_name": "RAG Architecture Notes",
        "title": "RAG Retrieval Process",
        "content": (
            "A RAG system retrieves relevant context and provides it "
            "to a language model to help generate a grounded response."
        ),
    },
]

print("\nGenerating answer using Gemma 3 4B...\n")

result = generator.generate(question, evidence)

print("STATUS:", result.status)
print("\nANSWER:\n", result.answer)
print("\nCLAIMS:")

for claim in result.claims:
    print("\nClaim:", claim.text)
    print("Evidence IDs:", claim.evidence_ids)

print("\nLIMITATIONS:", result.limitations)
print("EVIDENCE COUNT:", result.evidence_count)
print("GENERATION TIME:", result.generation_time, "seconds")
print("ERROR:", result.error)

if result.status != "success":
    raise SystemExit("Live answer generation did not succeed.")

print("\nLive inference test completed successfully.")

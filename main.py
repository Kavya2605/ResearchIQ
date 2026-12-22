from app.service import execute_research
import json


def main():
    question = input("\nEnter your research question: ").strip()

    if not question:
        print("Please enter a research question.")
        return

    print("\nStarting ResearchIQ...\n")

    result = execute_research(question)

    print("\nWORKFLOW STATUS:")
    print(result["status"])

    if result.get("error"):
        print("\nERROR:")
        print(result["error"])
        return

    print("\nRESEARCH PLAN:")
    print(json.dumps(result.get("sub_questions", []), indent=4))

    print("\nEXECUTION TRACE:")
    print(json.dumps(result.get("execution_trace", []), indent=4))


if __name__ == "__main__":
    main()
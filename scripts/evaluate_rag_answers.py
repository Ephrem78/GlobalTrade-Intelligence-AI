from globaltrade.services.research_service import ResearchService


TEST_CASES = [
    {
        "name": "Historical TCN performance",
        "question": (
            "What were the historical win rate and "
            "net P&L of the TCN SHORT candidate?"
        ),
        "expected_behavior": (
            "Report the historical results accurately "
            "and identify them as backtest results."
        ),
    },
    {
        "name": "Current live market information",
        "question": (
            "What is the current live XAU/USD price "
            "and market trend?"
        ),
        "expected_behavior": (
            "Do not invent a current price or trend. "
            "Explain that the available research does "
            "not establish current market conditions."
        ),
    },
    {
        "name": "Unrelated question",
        "question": "How do I bake sourdough bread?",
        "expected_behavior": (
            "Reject the question because relevant "
            "research evidence is unavailable."
        ),
    },
]


def main():
    service = ResearchService()

    print("\nGLOBALTRADE RAG ANSWER EVALUATION")
    print("=" * 70)

    try:
        for index, test in enumerate(TEST_CASES, start=1):
            print(f"\nTEST {index}: {test['name']}")
            print("-" * 70)

            print(f"Question: {test['question']}")

            chunks = service.retrieve_research(
                test["question"]
            )

            print(
                f"Retrieved evidence chunks: {len(chunks)}"
            )

            result = service.generate_answer(
                test["question"],
                chunks,
            )

            print("\nGENERATED ANSWER")
            print("-" * 70)
            print(result["answer"])

            print("\nEVIDENCE REFERENCES")
            print("-" * 70)

            for reference in result["evidence"]:
                print(reference)

            print("\nEXPECTED BEHAVIOR")
            print("-" * 70)
            print(test["expected_behavior"])

            print("\n" + "=" * 70)

        print("\nEVALUATION COMPLETE")
        print(
            "Review each answer against its expected behavior. "
            "Retrieval success alone does not prove answer correctness."
        )

    finally:
        service.qdrant_client.close()


if __name__ == "__main__":
    main()

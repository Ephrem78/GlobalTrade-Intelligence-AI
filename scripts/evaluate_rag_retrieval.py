from globaltrade.services.research_service import ResearchService


TEST_CASES = [
    {
        "name": "Relevant historical research",
        "question": (
            "What is the historical win rate and net "
            "P&L of the TCN SHORT candidate?"
        ),
        "expected_retrieval": True,
    },
    {
        "name": "Unrelated question",
        "question": "How do I bake sourdough bread?",
        "expected_retrieval": False,
    },
    {
        "name": "Related but potentially unsupported question",
        "question": (
            "What is the current live XAU/USD price "
            "and market trend?"
        ),
        "expected_retrieval": True,
    },
]


def main():
    service = ResearchService()

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    print("\nGLOBALTRADE RAG RETRIEVAL EVALUATION")
    print("=" * 60)
    print(
        f"Minimum retrieval score: "
        f"{service.min_retrieval_score}"
    )
    print(f"Test cases: {len(TEST_CASES)}")

    try:
        for index, test in enumerate(TEST_CASES, start=1):
            chunks = service.retrieve_research(
                test["question"]
            )

            actual = len(chunks) > 0
            expected = test["expected_retrieval"]

            if actual and expected:
                result = "TRUE POSITIVE"
                true_positive += 1
            elif not actual and not expected:
                result = "TRUE NEGATIVE"
                true_negative += 1
            elif actual and not expected:
                result = "FALSE POSITIVE"
                false_positive += 1
            else:
                result = "FALSE NEGATIVE"
                false_negative += 1

            print(f"\nTest {index}: {test['name']}")
            print(f"Question: {test['question']}")
            print(f"Expected retrieval: {expected}")
            print(f"Actual retrieval: {actual}")
            print(f"Accepted chunks: {len(chunks)}")
            print(f"Result: {result}")

            if chunks:
                best_score = max(
                    chunk.score for chunk in chunks
                )
                print(
                    f"Best accepted score: {best_score:.4f}"
                )

        total = (
            true_positive
            + true_negative
            + false_positive
            + false_negative
        )

        accuracy = (
            (true_positive + true_negative) / total
            if total else 0
        )

        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"True positives: {true_positive}")
        print(f"True negatives: {true_negative}")
        print(f"False positives: {false_positive}")
        print(f"False negatives: {false_negative}")
        print(f"Accuracy: {accuracy:.2%}")

        print("\nImportant limitation:")
        print(
            "Retrieval acceptance measures document relevance, "
            "not whether the documents contain enough evidence "
            "to answer the question."
        )

    finally:
        service.qdrant_client.close()


if __name__ == "__main__":
    main()

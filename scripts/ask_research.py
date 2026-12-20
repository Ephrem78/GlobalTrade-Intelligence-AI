import sys

from globaltrade.services.research_service import ResearchService


def main():
    if len(sys.argv) < 2:
        print(
            'Usage: python scripts/ask_research.py '
            '"Your research question"'
        )
        return

    question = " ".join(sys.argv[1:])

    print("\nSearching GlobalTrade research...")

    service = ResearchService()
    result = service.ask(question)

    print(f"Retrieved chunks: {result['retrieved_chunks']}")

    print("\n" + "=" * 60)
    print("GLOBALTRADE RESEARCH ASSISTANT")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("RETRIEVED EVIDENCE REFERENCES")
    print("=" * 60)

    for index, reference in enumerate(
        result["evidence"],
        start=1,
    ):
        print(f"[E{index}] {reference}")


if __name__ == "__main__":
    main()

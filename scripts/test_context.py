"""Test script for the context-aware petition classification pipeline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.context_classifier import classify_petition  # noqa: E402


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = [
        ("there is a zebra", ("ambiguous", "insufficient_info")),
        ("there is a zebra crossing", ("ambiguous", "insufficient_info")),
        ("the zebra crossing paint has faded", ("valid", "confirm_needed")),
        ("please construct a zebra crossing near our school", ("valid", "confirm_needed")),
        ("a zebra is roaming on the road", ("unrelated", "ambiguous")),
        ("the streetlight is not working", ("valid", "confirm_needed")),
        ("garbage has not been collected", ("valid", "confirm_needed")),
        ("there is a pothole on the road", ("valid", "confirm_needed")),
        ("தண்ணீர்", ("insufficient_info", "ambiguous")),
        ("हमारे इलाके में पिछले पांच दिनों से पानी की आपूर्ति बंद है", ("valid", "confirm_needed")),
        ("మా వీధిలో ఐదు రోజులుగా తాగునీరు రావడం లేదు", ("valid", "confirm_needed")),
        ("", ("insufficient_info",)),
    ]

    passed = 0
    for text, allowed in cases:
        res = classify_petition(text)
        ok = res["classification_status"] in allowed
        passed += int(ok)
        mark = "PASS" if ok else "FAIL"
        print(
            f"[{mark}] {text[:40]:40s} | status={res['classification_status']:17s} "
            f"| intent={res['intent']:14s} | dept={str(res['predicted_department']):11s} "
            f"| conf={res['confidence']:.2f}"
        )

    # Test clarification follow-up
    clar = classify_petition("there is a zebra", clarification_response="A zebra crossing needs repair or repainting")
    print(
        f"\n[CLARIFICATION] 'there is a zebra' + repair -> status={clar['classification_status']} "
        f"| dept={clar['predicted_department']} | conf={clar['confidence']:.2f}"
    )
    print(f"\nPassed {passed}/{len(cases)} base cases.")


if __name__ == "__main__":
    main()

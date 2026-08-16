import json

from app.evaluation.pipeline import run_financebench


LIMIT = 10
HIT_KS = [1, 3, 5]
COLLECTION = "financebench_eval"
SKIP_FAITHFULNESS = False


def main() -> None:
    result = run_financebench(
        limit=LIMIT,
        hit_ks=HIT_KS,
        collection=COLLECTION,
        skip_faithfulness=SKIP_FAITHFULNESS,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

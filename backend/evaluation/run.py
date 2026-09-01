import sys
from backend.tests.evaluate import run_comprehensive_evaluation

def main():
    dataset_path = "backend/tests/data/expanded_rag_eval.json"
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    run_comprehensive_evaluation(dataset_path=dataset_path)

if __name__ == "__main__":
    main()

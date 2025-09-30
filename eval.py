import argparse
import pandas as pd
import os
import time
from utils import ModelCallHandler, ModelAnswerEvaluator
import datetime
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on question answering task")
    parser.add_argument(
        "--model_name", 
        type=str, 
        required=True,
        help="Name of the model to use"
    )
    parser.add_argument(
        "--model_access_method", 
        type=str, 
        required=True, 
        choices=[
            "vllm-python", 
            "vllm-python-lora", 
            "vllm-api", 
            "openai-azure-api", 
            "openai-api", 
            "huggingface-4bit"
        ],
        help="Method to access the model"
    )
    parser.add_argument(
        "--input_file", 
        type=str, 
        default="/data/user_data/ayudhs/textarena/ExploreToM/analyses/raw_scripts_dec4_questions_checkpoint-100_search_verified_True_n_10_budget_50.csv",
        help="Path to input CSV file"
    )
    parser.add_argument(
        "--output_file", 
        type=str, 
        default=None,
        help="Path to save the evaluation results (default: automatically generated based on model name)"
    )
    parser.add_argument(
        "--num_tries", 
        type=int, 
        default=1,
        help="Number of tries for verification (default: 1)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port number for the model server"
    )
    parser.add_argument(
        "--use_reasoning_prompt",
        action="store_true",
        help="Use reasoning prompt for evaluation"
    )
    return parser.parse_args()

def evaluate_with_custom_tries(evaluator, df, output_filename, num_tries=1):
    """Custom evaluation function to override num_tries parameter."""
    if os.path.exists(output_filename):
        return pd.read_csv(output_filename, index_col=0)
    
    model_response, is_answer_correct, raw_response = [], [], []
    start_time = time.time()
    ctr = 0
    
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating questions"):
        output, _ = evaluator.evaluate_question(
            row["story"], row["question"], row["expected_answer"], num_tries=num_tries, max_tokens=2048
        )

        model_response.append(output["model_response"])
        is_answer_correct.append(output["is_correct"])
        raw_response.append(output["raw_response"]) 
        ctr += 1
    
    df["model_response"] = model_response
    df["is_answer_correct"] = is_answer_correct
    df["raw_response"] = raw_response
    df.to_csv(output_filename)
    return df

def main():
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = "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"

    # Set default output file if not provided
    if args.output_file is None:
        timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        model_shortname = args.model_name.split("/")[-1]
        args.output_file = f"/data/user_data/ayudhs/textarena/ExploreToM/eval_results/results_{model_shortname}_{timestamp}.csv"
    
    print(f"Reading input file: {args.input_file}")
    df = pd.read_csv(args.input_file)

    # Shuffle the DataFrame and limit to 1000 rows
    print(f"Original DataFrame size: {len(df)}")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df = df.head(2000)
    print(f"Reduced DataFrame size: {len(df)}")
    
    # Initialize model handler and evaluator
    print(f"Initializing model: {args.model_name} with access method: {args.model_access_method}")
    model_handler = ModelCallHandler(
        model_name=args.model_name,
        model_access_method=args.model_access_method,
        port=args.port,
    )
    
    evaluator = ModelAnswerEvaluator(model_handler, use_reasoning_prompt=args.use_reasoning_prompt)
    
    # Evaluate questions
    print(f"Starting evaluation on {len(df)} items with num_tries={args.num_tries}")
    
    if args.num_tries == 1:
        # Use the built-in method
        results_df = evaluator.evaluate_file(df, args.output_file, max_tokens=2048)
    else:
        # Use custom method that allows configuring num_tries
        results_df = evaluate_with_custom_tries(evaluator, df, args.output_file, args.num_tries)
    
    return results_df, args.output_file

if __name__ == "__main__":
    results_df, output_file = main()
    
    # Print summary statistics
    correct_count = results_df["is_answer_correct"].sum()
    total_count = len(results_df)
    accuracy = correct_count / total_count * 100
    print(f"Evaluation complete. Results saved to {output_file}")
    print(f"Accuracy: {accuracy:.2f}% ({correct_count}/{total_count})")
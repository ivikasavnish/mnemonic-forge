"""Ask a trained local adapter for a structured route and answer."""
import argparse
import json
from pathlib import Path

from finetune import SYSTEM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--adapter', type=Path, default=Path('outputs/memory/adapter-epoch1'))
    parser.add_argument('--context', type=Path, help='JSON list of source_id/text evidence objects')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--verify-equation', action='store_true', help='Check supported integer linear equation answers')
    args = parser.parse_args()
    context = json.loads(args.context.read_text()) if args.context else []
    if not isinstance(context, list) or any(
        not isinstance(item, dict) or set(item) != {'source_id', 'text'}
        or any(not isinstance(value, str) for value in item.values()) for item in context
    ):
        parser.error('context must be a list of source_id/text string objects')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    torch.set_num_threads(4)
    report = json.loads((args.adapter / 'run.json').read_text())
    from enrichment import load, enrich_input
    enrichment = load(args.adapter/'enrichment.json') if (args.adapter/'enrichment.json').exists() else None
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(report['base_model'], local_files_only=True, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    inputs = tokenizer.apply_chat_template([
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': json.dumps(enrich_input({'question': args.question, 'context': context}, enrichment) if enrichment else {'question': args.question, 'context': context})}
    ], tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True)
    if inputs['input_ids'].shape[1] + args.max_new_tokens > model.config.max_position_embeddings:
        parser.error('input and generation budget exceed model context window')
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    # Print raw model output, including malformed output; never silently repair answers.
    if args.verify_equation:
        from verify import verify_equation
        try:
            prediction = json.loads(text)
        except ValueError:
            prediction = None
        print(json.dumps({'raw_prediction': text, 'verification': verify_equation(args.question, prediction)}))
    else:
        print(text)


if __name__ == '__main__':
    main()

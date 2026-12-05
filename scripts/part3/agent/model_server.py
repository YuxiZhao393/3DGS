#!/usr/bin/env python3
"""Offline resident Qwen3.5 process; structured requests over stdin, no port."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def emit(value):
    print('AGENT_RESPONSE '+json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)


def build_messages(observation,previous_response,root):
    from reconstruction.part3.extensions.agentic.autonomous_prompt import SYSTEM,initial_message
    for path in observation['contact_sheets']:
        image=Path(path).resolve(strict=True)
        allowed = Path(os.environ.get('CV_AGENT_EVIDENCE_ROOT', root/'runs')).resolve()
        if not image.is_relative_to(allowed) or image.suffix.lower() not in ('.jpg','.png'):
            raise ValueError('Only rendered Agent evidence contact sheets are permitted')
        if 'agentic' not in image.parts:
            raise ValueError('Evaluation/test RGB cannot be used as model evidence')
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[dict(type='text',text=
        'Continue the camera-planning session using the authoritative current state, measured planning history and actual previous command below. No old state is assumed to remain implicit. All camera choices remain yours.')])]
    if previous_response is not None:
        messages.append(dict(role='assistant',content=previous_response))
    messages.append(initial_message(observation))
    return messages


def processor_inputs(processor,messages,max_pixels):
    # Resize the complete contact sheets, preserving all views and labels.
    # PIL image values avoid any URL/network resolution inside Transformers.
    from PIL import Image
    import copy
    messages=copy.deepcopy(messages)
    for message in messages:
        if isinstance(message['content'],list):
            for block in message['content']:
                if block['type']=='image':
                    image=Image.open(block['image']).convert('RGB')
                    scale=min(1.,(max_pixels/(image.width*image.height))**.5)
                    if scale<1.:
                        image=image.resize((max(32,round(image.width*scale)),max(32,round(image.height*scale))),Image.Resampling.BILINEAR)
                    block['image']=image
    return processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
        enable_thinking=False,return_dict=True,return_tensors='pt')


def validate_model_directory(directory):
    ready=json.loads((directory/'READY.json').read_text())
    config=json.loads((directory/'config.json').read_text())
    if ready['model']!='Qwen/Qwen3.5-27B' or ready['source']!='ModelScope' or config['model_type']!='qwen3_5':
        raise ValueError('Expected verified, local ModelScope Qwen3.5-27B')
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-directory',type=Path,required=True)
    args=parser.parse_args()
    for key in list(os.environ):
        if key.lower().endswith('_proxy'):os.environ.pop(key)
    os.environ.update(NO_PROXY='*',no_proxy='*',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    root=Path(os.environ['CV_PART3_PROJECT_ROOT']).resolve()
    directory=args.model_directory.resolve(strict=True)
    config=validate_model_directory(directory)
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        import transformers
        import xgrammar as xgr
        from xgrammar.contrib.hf import LogitsProcessor
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration,set_seed
        from reconstruction.part3.extensions.agentic.autonomous_contract import parse
        started=time.monotonic()
        processor=AutoProcessor.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(directory,local_files_only=True,
            trust_remote_code=False,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa')
        model.eval()
        eos=model.generation_config.eos_token_id
        eos=eos if isinstance(eos,list) else [eos]
        info=xgr.TokenizerInfo.from_huggingface(processor.tokenizer,vocab_size=config['text_config']['vocab_size'],stop_token_ids=eos)
        compiler=xgr.GrammarCompiler(info,max_threads=8)
        sys.stderr.write(json.dumps(dict(status='model_loaded',model='Qwen/Qwen3.5-27B',dtype='bfloat16',
            transformers=transformers.__version__,torch=torch.__version__,seconds=time.monotonic()-started,
            allocated_bytes=torch.cuda.memory_allocated()))+'\n')
        sys.stderr.flush()
    previous_raw=None
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('close'):return
        try:
            if request.get('previous_response')!=previous_raw:
                raise ValueError('Model session previous response does not match actual inference')
            started=time.monotonic();options=request['options']
            if options['model']!='Qwen/Qwen3.5-27B':raise ValueError('Model identity changed')
            with contextlib.redirect_stdout(sys.stderr),torch.inference_mode():
                messages=build_messages(request['observation'],previous_raw,root)
                inputs=processor_inputs(processor,messages,options['model_image_max_pixels'])
                prompt_tokens=inputs['input_ids'].shape[1]
                if prompt_tokens+options['model_tokens']>options['max_context_tokens']:
                    raise ValueError(f'Context resource limit exceeded: {prompt_tokens} input + {options["model_tokens"]} output; evidence is not silently truncated')
                compiled=compiler.compile_json_schema(json.dumps(request['schema']),strict_mode=True)
                # Grammar matchers contain mutable per-generation state.
                grammar=LogitsProcessor(compiled)
                inputs=inputs.to(model.device)
                set_seed(request['seed'])
                output=model.generate(**inputs,max_new_tokens=options['model_tokens'],
                    logits_processor=[grammar],logits_to_keep=1,**options['model_decoding'])
                tokens=output[0,prompt_tokens:]
                raw=processor.tokenizer.decode(tokens,skip_special_tokens=True)
                parse(raw)
                del output,inputs
                torch.cuda.empty_cache()
            previous_raw=raw
            emit(dict(actual_model_inference=True,raw=raw,model='Qwen/Qwen3.5-27B',
                dtype='bfloat16',thinking=False,grammar_constrained=True,input_tokens=prompt_tokens,
                output_tokens=len(tokens),seconds=time.monotonic()-started,
                context_strategy='authoritative_state_measured_history_and_previous_action',test_rgb_used=False))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit(dict(actual_model_inference=False,error=type(exc).__name__+': '+str(exc)))


if __name__=='__main__':main()

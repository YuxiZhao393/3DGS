#!/usr/bin/env python3
"""CPU adaptation: real tokenizer/processor/grammar and model class, no inference."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepared-root',type=Path,required=True,help='Directory containing <course-scene>/training.json and view_targets.json')
    parser.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args()
    directory=args.directory.resolve();source=Path(__file__).resolve().parents[3]
    import torch,transformers,xgrammar as xgr
    from transformers import AutoConfig,AutoProcessor,Qwen3_5ForConditionalGeneration
    from PIL import Image
    from reconstruction.part3.extensions.agentic.autonomous_contract import initial_state,schema,DEFAULTS
    from reconstruction.part3.protocol import ROOT,read_json,sha256,write_json
    spec=importlib.util.spec_from_file_location('qwen35_agent_server_cpu',source/'scripts/part3/agent/model_server.py')
    server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)
    manifest=read_json(directory/'modelscope_manifest.json')
    for item in manifest['files']:
        if item['size']>16*1024*1024:continue
        path=directory/item['path']
        if path.stat().st_size!=item['size'] or sha256(path)!=item['sha256']:raise ValueError('Metadata bytes differ: '+item['path'])
    if not args.metadata_only:
        ready=read_json(directory/'READY.json')
        if ready['model']!=DEFAULTS['model'] or ready['manifest_sha256']!=sha256(directory/'modelscope_manifest.json'):
            raise ValueError('Download receipt differs')
        for item in manifest['files']:
            if (directory/item['path']).stat().st_size!=item['size']:raise ValueError('Incomplete model shard')
    config=AutoConfig.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    if config.model_type!='qwen3_5' or config.architectures!=['Qwen3_5ForConditionalGeneration']:
        raise ValueError('Wrong model architecture')
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=True):
        skeleton=Qwen3_5ForConditionalGeneration(config)
    parameter_count=sum(parameter.numel() for parameter in skeleton.parameters())
    if not all(parameter.device.type=='meta' for parameter in skeleton.parameters()):
        raise ValueError('CPU model construction allocated real model weights')
    del skeleton
    processor=AutoProcessor.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    info=xgr.TokenizerInfo.from_huggingface(processor.tokenizer,vocab_size=config.text_config.vocab_size,
        stop_token_ids=read_json(directory/'generation_config.json')['eos_token_id'])
    compiler=xgr.GrammarCompiler(info,max_threads=4)
    counts=[]
    for dataset,tag in [('DL3DV-2','dl3dv'),('Re10k-1','re10k'),('Waymo-405841','waymo')]:
        old=args.prepared_root/dataset
        training=read_json(old/'training.json');plan=read_json(old/'view_targets.json')
        state=initial_state(training,plan,1,None,DEFAULTS);state.update(candidate_rows=[],turn=1,past_round_ids=[])
        grammar=compiler.compile_json_schema(json.dumps(schema(state)),strict_mode=True)
        sample=dict(assessment=dict(observations=['g000 has measured support.','g001 has measured support.'],
            allocation_strategy='Inspect supported complementary cameras.',pose_strategy='Compare actual poses.',risk='Avoid redundant observations.'),
            action='inspect',intent='Inspect measured evidence.',view_ids=['g000'],width=160)
        matcher=xgr.GrammarMatcher(grammar)
        if not matcher.accept_string(json.dumps(sample,separators=(',',':'))):raise ValueError('Real JSON schema cannot accept a valid tool command')
        counts.append(dict(dataset=dataset,real_cameras=len(training['cameras']),target_cameras=len(plan['targets']),grammar_compiled=True))
    with tempfile.TemporaryDirectory(prefix='qwen35_processor_cpu_') as tmp:
        image=Path(tmp)/'synthetic.png';Image.new('RGB',(256,256),(100,120,140)).save(image)
        messages=[dict(role='user',content=[dict(type='image',image=str(image)),dict(type='text',text='Return a JSON observation.')])]
        inputs=server.processor_inputs(processor,messages,262144)
        if inputs['pixel_values'].numel()==0 or not torch.isfinite(inputs['pixel_values']).all():raise ValueError('Invalid actual image processor output')
        prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if '</think>' not in prompt.split('<|im_start|>assistant')[-1]:raise ValueError('Non-thinking template not applied')
        vision_shape=list(inputs['pixel_values'].shape)
    if torch.cuda.is_initialized():raise RuntimeError('CPU preparation initialized CUDA')
    report=dict(passed=True,model=DEFAULTS['model'],directory=str(directory),source='ModelScope',dtype='bfloat16',
        thinking=False,grammar_constrained_json=True,transformers=transformers.__version__,torch=torch.__version__,
        manifest_sha256=sha256(directory/'modelscope_manifest.json'),model_config_sha256=sha256(directory/'config.json'),
        metadata_only=args.metadata_only,meta_model_parameters=parameter_count,vision_tensor_shape=vision_shape,scenes=counts,cuda_context_initialized=False,
        scope='Real CPU tokenizer/image/template/schema verification; model class resolved, no actual model forward or GPU startup test')
    write_json(args.output,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
